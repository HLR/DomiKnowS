import math
from collections import ChainMap, OrderedDict
import torch

from domiknows.graph.concept import Concept, EnumConcept
from domiknows.graph import LcElement, LogicalConstrain, V
from domiknows.graph import CandidateSelection
from domiknows.graph.candidates import getCandidates
from domiknows.graph.logicalConstrain import (iotaL, miotaL, sumL, queryL, _CountBaseL,
                                             _AccumulatedCountBaseL, _CompareCountsBaseL)


class LogicalConstraintConstructor:
    """
    Helper class for constructing logical constraints.
    
    This class handles the construction of logical constraints by processing
    concepts, variables, and nested constraints. It's independent of the ILP
    solver and can be used by various functionalities (ILP inference, loss
    calculation, verification, etc.).
    """
    
    def __init__(self, logger):
        """
        Initialize the constraint constructor.
        
        Args:
            logger: Logger instance for debugging/info messages
        """
        self.myLogger = logger
        self.current_device = None
        self.current_dtype = None
        
    def _get_dtype(self):
        """Get current dtype, defaulting to float32 if not yet detected."""
        if self.current_dtype is not None:
            return self.current_dtype
        return torch.float32  # Default to float32 (standard neural network output)
    
    def _detect_dtype_from_datanode(self, dn, xPkey):
        """
        Detect and set dtype from datanode.
        
        First checks if datanode has current_dtype attribute set (from builder).
        If not, tries to detect from attribute values.
        
        Args:
            dn: Datanode to detect dtype from
            xPkey: Key for accessing predictions
        """
        # First try to use dtype from datanode if available
        if hasattr(dn, 'current_dtype') and dn.current_dtype is not None:
            self.current_dtype = dn.current_dtype
            self.myLogger.info(f'Using dtype {self.current_dtype} from datanode')
            return
        
        # Fallback: try to detect from attributes
        if dn.getAttribute(xPkey) is not None:
            attr_value = dn.getAttribute(xPkey)
            if torch.is_tensor(attr_value):
                self.current_dtype = attr_value.dtype
                self.myLogger.info(f'Detected dtype {self.current_dtype} from datanode attribute')
                return
        
        # If still not detected, keep None (will use default in _get_dtype)
        self.myLogger.debug('Could not detect dtype from datanode, will use default')
        
    def getConcept(self, concept):
        return concept[0]
    
    def getConceptName(self, concept):
        return concept[0].name
    
    def conceptIsBinary(self, concept):
        return concept[2] is None
    
    def conceptIsMultiClass(self, concept):
        return concept[2] is not None
    
    def valueToBeSkipped(self, x):
        """Check if value is NaN or Inf and should be skipped"""
        # Detach tensor if needed to avoid autograd warnings
        if isinstance(x, torch.Tensor):
            x = x.detach().item()
        return math.isnan(x) or math.isinf(x)
    
    def getLabel(self, dn, conceptRelation):
        """Get Ground Truth for provided concept"""
        value = dn.getAttribute(conceptRelation, 'label')
        return value
    
    def getDatanodesForConcept(self, rootDn, currentName, conceptToDNSCash=None):
        if conceptToDNSCash is None or currentName is None:
            conceptToDNSCash = {}
            if currentName is None:
                return  # Just reset cash
            
        if currentName in conceptToDNSCash:
            dns = conceptToDNSCash[currentName]
        else:
            rootConcept = rootDn.findRootConceptOrRelation(currentName)
            dns = rootDn.findDatanodes(select=rootConcept)
            conceptToDNSCash[currentName] = dns
            
        return dns
    
    @staticmethod
    def _circuit_probability(value, class_index):
        """Return one scalar class probability without detaching autograd."""
        if not torch.is_tensor(value):
            return torch.as_tensor(value, dtype=torch.get_default_dtype()).reshape(())
        squeezed = value.squeeze()
        if squeezed.numel() == 1:
            return squeezed.reshape(())
        return squeezed.reshape(-1)[int(class_index)]

    def _circuit_leaf(self, dn, xPkey, e, concept):
        """Create a stable, categorical-aware circuit leaf handle."""
        from domiknows.solver.circuitBooleanMethods import CircuitLeaf
        capture = getattr(self, '_incremental_circuit_capture', None)
        if capture is not None:
            capture.append((dn, xPkey, e, concept))

        concept_name, label_index, class_index = e
        instance_id = dn.getInstanceID()
        raw = dn.getAttribute(xPkey)
        fixed_value = self.isVariableFixed(dn, concept_name, e)

        if isinstance(concept, EnumConcept):
            values = raw.squeeze().reshape(-1)
            domain_size = len(concept.enum)
            if values.numel() < domain_size:
                raise ValueError(
                    f"EnumConcept {concept_name!r} exposes {values.numel()} probabilities "
                    f"for a {domain_size}-value domain"
                )
            probabilities = tuple(values[index] for index in range(domain_size))
            variable_key = ("categorical", concept_name, instance_id)
            value_index = int(label_index)
            probability = probabilities[value_index]
            categorical = True
        else:
            # is_a sibling concepts are one categorical variable when a parent
            # has multiple subclasses.  Gather all sibling true-probabilities
            # now so a formula mentioning only one sibling still has a complete
            # categorical distribution for WMC.
            categorical_parent = None
            siblings = None
            for relation in getattr(concept, "_out", {}).get("is_a", []):
                parent = relation.dst
                candidates = [rel.src for rel in getattr(parent, "_in", {}).get("is_a", [])]
                # A property-family parent (e.g. object -> material ->
                # {metal,rubber}) is itself an is_a child.  A root/container
                # concept (e.g. entity -> {selected,material}) merely owns
                # independent predicates and must not make them one-hot.
                parent_is_property_family = bool(
                    getattr(parent, "_out", {}).get("is_a", [])
                )
                if len(candidates) > 1 and parent_is_property_family:
                    categorical_parent = parent
                    siblings = candidates
                    break

            if categorical_parent is not None:
                probabilities_list = []
                for sibling in siblings:
                    sibling_key = f"<{sibling.name}>" + xPkey[xPkey.index("/") :]
                    sibling_raw = dn.getAttribute(sibling_key)
                    if sibling_raw is None:
                        raise ValueError(
                            f"Missing probability for categorical sibling {sibling.name!r}"
                        )
                    sibling_values = sibling_raw.squeeze().reshape(-1)
                    sibling_probability = sibling_values[-1]
                    probabilities_list.append(sibling_probability)
                probabilities = tuple(probabilities_list)
                value_index = siblings.index(concept)
                probability = probabilities[value_index]
                variable_key = ("categorical", categorical_parent.name, instance_id)
                categorical = True
            else:
                probability = self._circuit_probability(raw, label_index)
                probabilities = (1.0 - probability, probability)
                variable_key = ("binary", (concept_name, instance_id, int(class_index)))
                value_index = 1
                categorical = False

        if fixed_value is not None:
            # isVariableFixed historically compares binary labels with the
            # storage index (0), whereas this handle denotes the positive
            # class (label 1). Recover the literal truth from the label value.
            if not isinstance(concept, EnumConcept):
                label = self.getLabel(dn, concept_name)
                if label is not None:
                    label_value = int(label.detach().reshape(-1)[0].item())
                    fixed_value = int(label_value == int(label_index))
            fixed_value = int(fixed_value)

        return CircuitLeaf(
            key=(concept_name, instance_id, int(class_index)),
            probability=probability,
            variable_key=variable_key,
            value_index=value_index,
            probabilities=probabilities,
            categorical=categorical,
            fixed_value=fixed_value,
        )

    try:
        from domiknows.solver.explanation.evidence import trace_leaf
    except (ImportError, ModuleNotFoundError):
        def trace_leaf(fn):
            return fn

    @trace_leaf
    def getMLResult(self, dn, xPkey, e, p, loss=False, sample=False,
                    circuit=False, concept=None):
        """
        Get ML result for a datanode and concept.
        
        Args:
            dn: Datanode
            xPkey: Key for accessing predictions
            e: Concept tuple (concept_name, label, index)
            p: Sample size (for sampling) or priority (for ILP)
            loss: Whether calculating loss
            sample: Whether generating samples
            circuit: Whether returning a stable exact-circuit leaf handle
            concept: Concrete Concept object used to recover categorical groups
            
        Returns:
            For ILP: ILP variable
            For loss without sample: Tensor value
            For loss with sample: Tuple of (sample, (probability, sample, variable_name))
        """
        if dn == None:
            raise Exception("No datanode provided")
        
        # Detect dtype early from datanode before creating any tensors
        if loss and self.current_dtype is None:
            self._detect_dtype_from_datanode(dn, xPkey)
                
        conceptName = e[0]
        
        sampleKey = '<' + conceptName + ">/sample" 
        if sample and sampleKey not in dn.getAttributes():
            dn.getAttributes()[sampleKey] = {}
        
        if dn.ontologyNode.name == conceptName:
            if circuit:
                return True
            if not sample:
                if "xP" in xPkey:
                    return 1
                elif loss:
                    tOne = torch.ones(1, device=self.current_device, requires_grad=True, dtype=self._get_dtype())
                else:
                    tOne = torch.ones(1, device=self.current_device, requires_grad=False, dtype=self._get_dtype())
                    
                tOneSqueezed = torch.squeeze(tOne)
                return tOneSqueezed
            else:
                sampleSize = p

                # Semantic sampling stores the complete assignment table under
                # the ``-1`` key.  Reuse it instead of trying to allocate a
                # tensor with a negative dimension.
                if sampleSize == -1:
                    sample_values = dn.getAttributes().get(sampleKey, {}).get(-1, {}).get(e[1])
                    if sample_values is None:
                        semantic_sample_size = getattr(self, 'semantic_sample_size', None)
                        if semantic_sample_size is None:
                            raise RuntimeError(
                                'Semantic sample size is unavailable for a structural node.'
                            )
                        sample_values = torch.ones(
                            semantic_sample_size,
                            dtype=torch.bool,
                            device=self.current_device,
                        )
                    xVarName = "%s_%s_is_%s" % (e[0], dn.getInstanceID(), e[1])
                    xP = torch.ones(
                        sample_values.shape[0],
                        device=self.current_device,
                        dtype=self._get_dtype(),
                    )
                    return (sample_values, (xP, sample_values, xVarName))

                if sampleSize not in dn.getAttributes()[sampleKey]: 
                    dn.getAttributes()[sampleKey][sampleSize] = {}
                    
                xVarName = "%s_%s_is_%s"%(e[0], dn.getInstanceID(), e[1])

                dn.getAttributes()[sampleKey][sampleSize][e[1]] = torch.ones(sampleSize, dtype=torch.bool, device=self.current_device)
                xP = torch.ones(sampleSize, device=self.current_device, dtype=self._get_dtype())
                
                return (dn.getAttributes()[sampleKey][sampleSize][e[1]], (xP, dn.getAttributes()[sampleKey][sampleSize][e[1]], xVarName))
        
        if dn.getAttribute(xPkey) == None:
            if not sample:
                return None
            else:   
                return ([None], (None, [None]))

        if circuit:
            if concept is None:
                raise ValueError("Circuit leaf construction requires the Concept object")
            return self._circuit_leaf(dn, xPkey, e, concept)
        
        if not loss:
            if "xP" in xPkey:
                vDn = dn.getAttribute(xPkey)[p][e[2]]
            elif "local/argmax" in xPkey:
                vDn = dn.getAttribute(xPkey)[e[1]]
            else:
                vDn = dn.getAttribute(xPkey)[e[2]]
                
            return vDn
        
        # Loss calculation
        isFiexd = self.isVariableFixed(dn, conceptName, e)

        if isFiexd != None:
            if isFiexd == 1:
                vDn = torch.tensor(1.0, device=self.current_device, requires_grad=True, dtype=self._get_dtype())
            else:
                vDn = torch.tensor(0.0, device=self.current_device, requires_grad=True, dtype=self._get_dtype())
        else:
            try:
                xPvalue = dn.getAttribute(xPkey)
                if (torch.is_tensor(xPvalue) and xPvalue.dim() == 1
                        and xPvalue.numel() == 1 and e[2] == 0):
                    # A binary ILP result holds a single element (the truth of
                    # the concept), so the [e[1]] class index used for two-class
                    # probability vectors would run past its end.
                    vDn = xPvalue[0]
                else:
                    vDn = xPvalue[e[1]]
                if torch.is_tensor(vDn):
                    self.current_dtype = vDn.dtype
            except IndexError: 
                vDn = None
    
        if not sample:
            return vDn
        
        if torch.is_tensor(vDn) and (len(vDn.shape) == 0 or len(vDn.shape) == 1 and vDn.shape[0] == 1):
            vDn = vDn.item()  
             
        sampleSize = p

        xVarName = "%s_%s_is_%s"%(e[0], dn.getInstanceID(), e[1])
                
        usedSampleSize = sampleSize
        if sampleSize == -1:
            usedSampleSize = dn.getAttributes()[sampleKey][-1][e[1]].shape[0]
        if isFiexd != None:  
            if isFiexd == 1:
                xP = torch.ones(usedSampleSize, device=self.current_device, requires_grad=True, dtype=self._get_dtype())
            else:
                xP = torch.zeros(usedSampleSize, device=self.current_device, requires_grad=True, dtype=self._get_dtype())
        else:
            xV = dn.getAttribute(xPkey)
            xEp = dn.getAttribute(xPkey).expand(usedSampleSize, len(xV.squeeze(0)))
            xP = xEp[:,e[1]]
          
        if sampleSize > -1: 
            if sampleSize not in dn.getAttributes()[sampleKey]: 
                dn.getAttributes()[sampleKey][sampleSize] = {}
                
            if e[1] not in dn.getAttributes()[sampleKey][sampleSize]:
                if vDn == None or vDn != vDn:
                    dn.getAttributes()[sampleKey][sampleSize][e[1]] = [None]
                else:
                    dn.getAttributes()[sampleKey][sampleSize][e[1]] = torch.bernoulli(xP)
            
        return (dn.getAttributes()[sampleKey][sampleSize][e[1]], (xP, dn.getAttributes()[sampleKey][sampleSize][e[1]], xVarName))
    
    def isVariableFixed(self, dn, conceptName, e):
        """Check if a variable is fixed by fixedL constraint"""
        fixedAttribute = None
        fixedValue = None
        
        if not hasattr(self, 'myGraph'):
            return None
            
        from domiknows.graph import fixedL
        
        for graph in self.myGraph:
            for _, lc in graph.allLogicalConstrains:
                if not lc.headLC or not lc.active:
                    continue
                    
                if type(lc) is not fixedL:
                    continue
                
                if not lc.e:
                    continue
                
                if lc.e[0][1] != conceptName:
                    continue
                
                fixedAttribute = lc.e[1].v[1].e[1]
                fixedValue = lc.e[1].v[1].e[2]
                break
                
        if fixedAttribute == None or fixedValue == None:
            return None
                      
        if fixedAttribute not in dn.getAttributes():
            return None
        
        attributeValue = dn.getAttribute(fixedAttribute).item()
        
        if attributeValue in fixedValue:
            pass
        elif (True in fixedValue) and attributeValue == 1:
            pass
        elif (False in fixedValue) and attributeValue == 0:
            pass
        else:
            return None
       
        vDnLabel = self.getLabel(dn, conceptName).item()

        if vDnLabel == e[2]:
            return 1
        else:
            return 0
    
    def fixedLSupport(self, _dn, conceptName, vDn, i, m):
        """Support for fixed constraints"""
        from gurobipy import Var
        
        vDnLabel = self.getLabel(_dn, conceptName).item()

        if isinstance(vDn, Var):                                 
            if vDnLabel == -100:
                vDn.VTag = "None" + vDn.VarName
            elif vDnLabel == i:
                vDn.VTag = "True" + vDn.VarName
            else:
                vDn.VTag = "False" + vDn.VarName
                
            m.update()
            return vDn
        elif torch.is_tensor(vDn):
            if vDnLabel == -100:
                return None
            elif vDnLabel == i:
                ones = torch.ones_like(vDn)
                return ones
            else:
                zeros = torch.zeros_like(vDn)
                return zeros
        else:
            if vDnLabel == -100:
                return None
            elif vDnLabel == i:
                return 1
            else:
                return 0
    
    @staticmethod
    def lossVariableWidth(e):
        """How many values a concept element contributes per candidate.

        A bare ``EnumConcept`` reference (``e[2] is None``) contributes one
        value per class; everything else contributes a single value.
        """
        concept = e[0]
        if isinstance(concept, EnumConcept) and e[2] is None:
            return len(concept.enum)
        return 1

    @staticmethod
    def stackLossColumns(vDns, width=1):
        """Batch N candidate groups into one group of ``width`` ``[N]`` tensors.

        Loss mode batches a variable across all of its groundings. A binary or
        class-indexed concept contributes one value per group, which yields the
        familiar single ``[[tensor[N]]]`` layout. A *bare* ``EnumConcept``
        contributes K values per group (one per class) and all K have to
        survive as separate entries, because consumers index them by class —
        ``sameVar`` reads ``group[j]`` per subclass and
        ``_collect_query_subclass_data`` documents "each row already contains K
        values". Keeping only ``v[0]`` silently reduces every such constraint to
        "is the first class", which is what the non-loss backends (ILP, verify,
        exact circuit) never did.

        Returns None when the groups cannot be stacked (a ``None`` candidate or
        a group narrower than ``width``), so the caller can fall back to the
        per-group layout.
        """
        if width < 1:
            return None
        try:
            if width == 1 and any(len(group) > 1 for group in vDns):
                # Relation/path candidates are a matrix of complete groundings;
                # retain every cell instead of silently keeping destination 0.
                columns = [torch.stack([
                    value for group in vDns for value in group
                ], dim=0)]
            else:
                columns = [torch.stack([v[j] for v in vDns], dim=0)
                           for j in range(width)]
        except (TypeError, IndexError):
            return None
        return [columns]

    def _recordRelationArguments(self, variableName, binding):
        """Remember which logical variables a relation variable ranges over.

        Relation variable names (``left_3``) are globally unique, so the record
        can outlive the (possibly nested) constraint that grounded it; see
        ``fillNestedPathBindings``.
        """
        if binding is None or len(binding[0]) < 2:
            return
        if not hasattr(self, '_relation_argument_names'):
            self._relation_argument_names = {}
        self._relation_argument_names[variableName] = tuple(binding[0])

    def fillNestedPathBindings(self, useLcVariables, variableVs, lcVariablesDns, bindings):
        """Bind path operands whose source relation was grounded in a nested constraint.

        In ``andL(A('a'), B('b'), orL(left('a','b'), ...))`` the compiler rewrites
        ``A('a')`` as a path ``(left_3, arg1)``.  The relation is grounded inside
        the nested ``orL`` only, so its binding never reaches this level,
        ``fillPathBindings`` cannot resolve the path, the unary operands stay
        unbound, joint grounding declines and the constraint silently evaluates
        False.  The path's argument names the logical variable directly
        (``arg1`` of ``left_3`` is ``a``); each operand row is matched to that
        variable's candidates by datanode identity.
        """
        registry = getattr(self, '_relation_argument_names', None)
        if not registry:
            return bindings

        def _node(candidate):
            if isinstance(candidate, (list, tuple)):
                return candidate[0] if len(candidate) == 1 else None
            return candidate

        for name, groups in useLcVariables.items():
            if name in bindings or not groups or name not in lcVariablesDns:
                continue
            path = getattr(variableVs.get(name), 'v', None)
            if not (isinstance(path, tuple) and len(path) == 2 and isinstance(path[0], str)):
                continue
            source, step = path
            if source in bindings or source not in registry:
                continue
            try:
                attr_names = [rel.name for rel in step.src.has_a()]
            except AttributeError:
                continue
            names = registry[source]
            if getattr(step, 'name', None) not in attr_names or len(attr_names) != len(names):
                continue
            var = names[attr_names.index(step.name)]
            if var not in lcVariablesDns:
                continue
            rows = len(groups)
            if (len(groups) == 1 and groups[0] and torch.is_tensor(groups[0][0])
                    and groups[0][0].numel() > 1):
                rows = groups[0][0].numel()
            # Enumerated row-for-row with the source relation (the usual
            # case).  The value depends on the projected argument only, so bind
            # it to that variable (repeated keys): a nested andL(B('b'),
            # left('b', 'c')) can then align it onto left's rows, which the
            # over-specified (a, b) grid would not allow.
            if len(names) == 2 and all(n in lcVariablesDns for n in names):
                n_src, n_dest = len(lcVariablesDns[names[0]]), len(lcVariablesDns[names[1]])
                if n_dest and rows == n_src * n_dest == len(lcVariablesDns.get(source, ())):
                    axis = attr_names.index(step.name)
                    bindings[name] = ((var,), [((r // n_dest) if axis == 0 else (r % n_dest),)
                                               for r in range(rows)])
                    continue
            position = {}
            for index, candidate in enumerate(lcVariablesDns[var]):
                node = _node(candidate)
                if node is not None:
                    position.setdefault(id(node), index)
            keys = []
            for candidate in lcVariablesDns[name]:
                node = _node(candidate)
                if node is None or id(node) not in position:
                    keys = None
                    break
                keys.append((position[id(node)],))
            if keys is None or len(keys) != rows:
                continue
            bindings[name] = ((var,), keys)
        return bindings

    @classmethod
    def fillPathBindings(cls, useLcVariables, variableVs, lcVariablesDns, bindings,
                         outer=None):
        """Give path-derived variables the grounding of the variable they walk from.

        ``big(path=('right_of_0', arg1))`` is enumerated row-for-row alongside
        ``right_of_0``, so it shares that variable's grounding. It only varies
        along the argument it projects, which ``reduceToCommonGrounding``
        discovers numerically (its rows are constant along the other axis).
        Runs to a fixpoint so chained paths resolve.
        """
        # A later relation expansion can duplicate values without changing the
        # original datanode list.  Mirror that deterministic nested-loop
        # expansion in the saved binding keys.
        cls._materializeBindingKeys(bindings)
        for name, groups in useLcVariables.items():
            if name not in bindings or not groups:
                continue
            row_count = len(groups)
            if (len(groups) == 1 and groups[0] and torch.is_tensor(groups[0][0])
                    and groups[0][0].numel() > 1):
                row_count = groups[0][0].numel()
            names, keys = bindings[name]
            if row_count > len(keys) and row_count % len(keys) == 0:
                repeat = row_count // len(keys)
                bindings[name] = (
                    names,
                    [key for key in keys for _ in range(repeat)],
                )

        for _ in range(len(useLcVariables) + 1):
            progressed = False
            for name in useLcVariables:
                if name in bindings or name not in lcVariablesDns:
                    continue
                variable = variableVs.get(name)
                path = getattr(variable, 'v', None) if variable is not None else None
                source_name = path if isinstance(path, str) else (
                    path[0] if isinstance(path, tuple) and path
                    and isinstance(path[0], str) else None
                )
                if source_name is None:
                    continue
                source = bindings.get(source_name)
                if source is None and outer:
                    # The walked variable may belong to an enclosing constraint
                    # (a path in a selector's condition that starts at the
                    # selector's answer variable).
                    source = outer.get(source_name)
                if source is None:
                    continue
                target_count = len(lcVariablesDns[name])
                if useLcVariables[name]:
                    target_count = len(useLcVariables[name])
                    if (len(useLcVariables[name]) == 1
                            and useLcVariables[name][0]
                            and torch.is_tensor(useLcVariables[name][0][0])
                            and useLcVariables[name][0][0].numel() > 1):
                        target_count = useLcVariables[name][0][0].numel()
                source_names, source_keys = source
                if target_count != len(source_keys):
                    if target_count % len(source_keys) != 0:
                        continue
                    repeat = target_count // len(source_keys)
                    source = (
                        source_names,
                        [key for key in source_keys for _ in range(repeat)],
                    )
                if target_count != len(source[1]):
                    continue
                bindings[name] = source
                progressed = True
            if not progressed:
                break
        return bindings

    @staticmethod
    def reduceSelectorToPrimaryGrounding(lc, useLcVariables, bindings,
                                         booleanProcessor, model=None):
        """Conjoin complete groundings, then fuzzy-OR them per answer entity."""
        primary = getattr(lc, 'selection_variable', None)
        bound = {
            name: binding for name, binding in bindings.items()
            if name in useLcVariables and primary in binding[0]
        }
        if primary is None or not bound:
            return useLcVariables
        fast = LogicalConstraintConstructor._reduceSelectorOnJointGrid(
            primary, useLcVariables, bound, booleanProcessor, model)
        if fast is not None:
            return fast
        LogicalConstraintConstructor._materializeBindingKeys(bindings)
        bound = {name: bindings[name] for name in bound}

        primary_order = []
        for names, keys in bound.values():
            primary_index = names.index(primary)
            for key in keys:
                candidate = key[primary_index]
                if candidate not in primary_order:
                    primary_order.append(candidate)

        primary_binding = next(iter(bound.values()))
        primary_index = primary_binding[0].index(primary)
        row_keys = primary_binding[1]
        buckets = OrderedDict((candidate, []) for candidate in primary_order)
        for row, key in enumerate(row_keys):
            buckets[key[primary_index]].append(row)

        layouts = {}
        sample_size = getattr(booleanProcessor, 'sampleSize', None)
        for name, groups in useLcVariables.items():
            if not groups:
                continue
            compatible_groups = [
                group for group in groups if group
                and all(torch.is_tensor(column) and column.numel() > 0
                        and not (sample_size and column.numel() == sample_size)
                        and len(row_keys) % column.numel() == 0
                        for column in group)
            ]
            layouts[name] = max(
                compatible_groups,
                key=lambda group: max(column.numel() for column in group),
                default=None,
            )

        aligned = []

        def value_for_row(value, row, candidate_position):
            """Project a value batched on an earlier expansion onto this row.

            Chained paths expand groundings as nested loops.  A first-hop
            tensor may therefore still have 16 values after the second hop has
            expanded the complete grounding table to 64 rows.  Each earlier
            value applies to one contiguous block of four later rows.
            """
            if not torch.is_tensor(value):
                return value
            flat = value.reshape(-1)
            if sample_size and flat.numel() == sample_size:
                return value
            if flat.numel() == 1:
                return flat[0]
            if flat.numel() == len(row_keys):
                return flat[row]
            if len(row_keys) % flat.numel() == 0:
                block_size = len(row_keys) // flat.numel()
                return flat[row // block_size]
            if flat.numel() == len(primary_order):
                return flat[candidate_position]
            return value

        for candidate in primary_order:
            candidate_position = primary_order.index(candidate)
            grounding_conditions = []
            for row in buckets[candidate]:
                conjunction = []
                for name, groups in useLcVariables.items():
                    if not groups:
                        continue
                    if layouts.get(name) is not None:
                        conjunction.extend(
                            value_for_row(column, row, candidate_position)
                            for column in layouts[name]
                        )
                    elif row < len(groups):
                        conjunction.extend(
                            value_for_row(value, row, candidate_position)
                            for value in groups[row]
                        )
                    elif len(groups) == 1:
                        conjunction.extend(
                            value_for_row(value, row, candidate_position)
                            for value in groups[0]
                        )
                conjunction = [value for value in conjunction if value is not None]
                conjunction = [
                    value.reshape(())
                    if torch.is_tensor(value) and value.numel() == 1
                    else value
                    for value in conjunction
                ]
                if conjunction:
                    grounding_conditions.append(
                        booleanProcessor.andVar(model, *conjunction)
                    )
            if not grounding_conditions:
                aligned.append([None])
            elif len(grounding_conditions) == 1:
                aligned.append([grounding_conditions[0]])
            else:
                aligned.append([
                    booleanProcessor.orVar(model, *grounding_conditions)
                ])

        return OrderedDict((('_selector_condition', aligned),))

    @staticmethod
    def commonGroundingBinding(useLcVariables, bindings):
        """``(names, LongTensor grid)`` when every bound operand shares one
        grounding (the co-grounded case that needs no join), else None.  Lets a
        parent entity selector reduce a nested result the same way as a joined
        one."""
        bound = [bindings[n] for n in useLcVariables if n in bindings]
        if not bound:
            return None
        names0, keys0 = bound[0]
        for names, keys in bound[1:]:
            if tuple(names) != tuple(names0):
                return None
            if torch.is_tensor(keys0) and torch.is_tensor(keys):
                if keys.shape != keys0.shape or not torch.equal(keys, keys0):
                    return None
            elif torch.is_tensor(keys0) or torch.is_tensor(keys) or list(keys) != list(keys0):
                return None
        device = None
        for groups in useLcVariables.values():
            for group in groups or ():
                for value in group or ():
                    if torch.is_tensor(value):
                        device = value.device
                        break
                if device is not None:
                    break
            if device is not None:
                break
        grid = keys0 if torch.is_tensor(keys0) else torch.tensor(
            [tuple(k) for k in keys0], dtype=torch.long, device=device
        ).reshape(len(keys0), len(names0))
        return (tuple(names0), grid)

    @staticmethod
    def _reduceSelectorOnJointGrid(primary, useLcVariables, bound, booleanProcessor, model):
        """Vectorised selector reduction when an operand carries a joint grid.

        Every bound operand must be in loss layout (``[[col, ...]]`` with one
        value per joint row) and share the same grid; scalars broadcast.
        Rows are conjoined with the boolean processor, then OR-ed per primary
        candidate with the processor's t-norm.  Returns None to fall back.
        """
        grids = [keys for names, keys in bound.values() if torch.is_tensor(keys)]
        if not grids:
            return None
        grid = grids[0]
        names0 = next(names for names, keys in bound.values() if torch.is_tensor(keys))
        if any(not torch.is_tensor(k) or k.shape != grid.shape or not torch.equal(k, grid)
               for _, k in bound.values()):
            return None
        rows = grid.shape[0]
        columns = []
        for name, groups in useLcVariables.items():
            if not groups:
                continue
            if len(groups) == 1 and groups[0] and all(torch.is_tensor(c) for c in groups[0]):
                for c in groups[0]:
                    if c.numel() == rows:
                        columns.append(c.reshape(rows))
                    elif c.numel() == 1:
                        columns.append(c.reshape(1).expand(rows))
                    else:
                        return None
            else:
                return None
        if not columns:
            return None
        conj = columns[0] if len(columns) == 1 else booleanProcessor.andVar(model, *columns)
        if not torch.is_tensor(conj) or conj.numel() != rows:
            return None
        conj = conj.reshape(rows)
        grid = grid.to(conj.device)
        pidx = grid[:, names0.index(primary)]
        candidates = torch.unique(pidx, sorted=True)
        positions = torch.searchsorted(candidates, pidx)
        tnorm = getattr(booleanProcessor, 'tnorm', 'P')
        n = candidates.numel()
        if tnorm == 'G':
            out = torch.full((n,), float('-inf'), dtype=conj.dtype, device=conj.device)
            out = out.scatter_reduce(0, positions, conj, reduce='amax', include_self=True)
        elif tnorm == 'L':
            out = torch.zeros(n, dtype=conj.dtype, device=conj.device).scatter_add(0, positions, conj)
            out = out.clamp(max=1.0)
        else:  # product t-norm: OR = 1 - prod(1 - p)
            log_c = torch.log((1 - conj).clamp(min=1e-12))
            out = 1 - torch.exp(torch.zeros(n, dtype=conj.dtype, device=conj.device)
                                .scatter_add(0, positions, log_c))
        aligned = [[out[i]] for i in range(n)]
        return OrderedDict((('_selector_condition', aligned),))

    @staticmethod
    def groundingBinding(variable, dnsList, lcVariablesDns):
        """Which logical variables a candidate set ranges over, and per-row indices.

        Returns ``(names, keys)`` where ``names`` are the constraint's logical
        variable names (e.g. ``('z', 'x')`` for ``right_of('z','x')``) and
        ``keys[r]`` holds that row's index into each of those variables'
        candidate lists. Returns None when the grounding cannot be determined,
        in which case callers must leave the variable alone.

        A relation variable is enumerated as a nested loop over its source and
        destination candidates (see ``getDatanoteForVariable``), so row ``r``
        decomposes arithmetically into ``(r // n_dest, r % n_dest)``.
        """
        if variable is None:
            return None
        rows = len(dnsList)
        if rows == 0:
            return None

        relVarInfo = getattr(variable, 'relVarInfo', None)
        if relVarInfo:
            names = tuple(relVarInfo.keys())
            if len(names) != 2 or any(n not in lcVariablesDns for n in names):
                return None
            n_src = len(lcVariablesDns[names[0]])
            n_dest = len(lcVariablesDns[names[1]])
            if not n_dest or rows != n_src * n_dest:
                return None
            return names, [(r // n_dest, r % n_dest) for r in range(rows)]

        # A plain logical variable ranges over itself, one row per candidate.
        if getattr(variable, 'name', None) and getattr(variable, 'v', None) is None:
            return (variable.name,), [(r,) for r in range(rows)]

        return None

    @staticmethod
    def expandBatchedGroup(old_structure, mapping, pre_expansion_len):
        """Realign a batched loss variable onto the expanded grounding rows.

        Loss mode keeps a variable as ONE group of 1-D tensors, one value per
        grounded row.  The per-group realignment used for the row-per-group
        layout would copy that whole tensor into every expanded row; index it
        with the expansion mapping instead.  Returns None when the variable is
        not in the batched layout (the caller then uses the per-group path), and the
        variable unchanged when it already has one value per expanded row.
        """
        if len(old_structure) != 1 or not old_structure[0]:
            return None
        columns = old_structure[0]
        if not all(torch.is_tensor(c) and c.dim() == 1 for c in columns):
            return None
        sizes = {c.numel() for c in columns}
        if len(sizes) != 1:
            return None
        size = sizes.pop()
        if size == len(mapping) and size != pre_expansion_len:
            # Already one value per expanded row (a relation variable gathered
            # over its own rows): nothing to realign.
            return old_structure
        if pre_expansion_len < 2 or size != pre_expansion_len:
            return None
        rows = torch.tensor([group for group, _ in mapping], dtype=torch.long,
                            device=columns[0].device)
        return [[c[rows] for c in columns]]

    @staticmethod
    def _materializeBindingKeys(bindings):
        """Joint-grounding bindings keep their row keys as a LongTensor grid;
        the row-wise helpers below want lists of index tuples."""
        for name, binding in list(bindings.items()):
            names, keys = binding
            if torch.is_tensor(keys):
                bindings[name] = (names, [tuple(row) for row in keys.tolist()])
        return bindings

    def selectorResultBinding(self, lc, useLcVariables, bindings, output):
        """Grounding binding of an ILP entity-selector result.

        The selection holds one variable per candidate of the answer variable,
        in first-seen candidate order.  Recording that lets a parent connective
        join the selection with operands grounded on the same variable
        (``andL(color('a'), iotaL(...))``) instead of failing on row counts.
        """
        primary = getattr(lc, 'selection_variable', None)
        if primary is None or not output or len(output) != 1:
            return None
        self._materializeBindingKeys(bindings)
        order = OrderedDict()
        # The selector's own operands may be a folded condition without a
        # binding of its own, so read the candidates from every binding that
        # spans the answer variable.
        for binding in bindings.values():
            if primary in binding[0]:
                index = binding[0].index(primary)
                for key in binding[1]:
                    order.setdefault(key[index], None)
        if not order or not isinstance(output[0], (list, tuple)) or len(output[0]) != len(order):
            return None
        return ((primary,), [(candidate,) for candidate in order])

    @staticmethod
    def reduceToCommonGrounding(useLcVariables, bindings, booleanProcessor):
        """Existentially quantify each operand down to the shared variables.

        Two relations that share a variable — ``andL(right_of('z','x'),
        left_of('z','y'))`` — are enumerated over different tuples, ``(z,x)``
        and ``(z,y)``. Multiplying them row-by-row silently forces ``x == y``,
        because both enumerations happen to place ``z`` on the same axis. The
        correct reading quantifies the unshared variables away first::

            phi(z) = (exists x. right_of(z,x)) and (exists y. left_of(z,y))

        so every operand is reduced onto the variables common to all of them and
        the conjunction is then well-posed. Existential quantification is OR over
        the quantified axis, using the active t-norm. When an operand does not
        actually vary along the axis (its rows are duplicates, as for a predicate
        on ``z`` that expansion replicated across ``x``) the group is collapsed by
        taking one representative instead — OR-ing identical values would inflate
        them under a non-idempotent t-norm.

        No-ops unless at least two operands have known, *differing* variable
        sets, so co-grounded constraints keep their exact current behaviour.
        """
        LogicalConstraintConstructor._materializeBindingKeys(bindings)
        bound = {n: bindings[n] for n in useLcVariables if n in bindings}
        varSets = {n: set(b[0]) for n, b in bound.items()}
        if len(bound) < 2 or len({frozenset(s) for s in varSets.values()}) < 2:
            return useLcVariables

        common = set.intersection(*varSets.values())
        if not common:
            return useLcVariables

        # Any operand we cannot place in the shared frame would be left at the
        # wrong length; rather than guess, decline the whole reduction.
        for name, groups in useLcVariables.items():
            if name in bound:
                continue
            if not (groups and len(groups) == 1 and len(groups[0]) >= 1
                    and torch.is_tensor(groups[0][0]) and groups[0][0].numel() == 1):
                return useLcVariables

        reduced = OrderedDict()
        commonOrder = None
        for name, groups in useLcVariables.items():
            if name not in bound:
                reduced[name] = groups  # scalar: broadcasts, nothing to align
                continue

            names, keys = bound[name]
            keepIdx = [i for i, v in enumerate(names) if v in common]
            buckets = OrderedDict()
            for row, key in enumerate(keys):
                buckets.setdefault(tuple(key[i] for i in keepIdx), []).append(row)

            if commonOrder is None:
                commonOrder = list(buckets.keys())

            columns = []
            for column in groups[0]:
                values = []
                for bucketKey in commonOrder:
                    rowsInBucket = buckets.get(bucketKey, [])
                    if not rowsInBucket:
                        values.append(torch.zeros((), dtype=column.dtype, device=column.device))
                        continue
                    picked = column[rowsInBucket]
                    if picked.numel() == 1 or bool(torch.allclose(picked, picked[:1].expand_as(picked))):
                        values.append(picked[0])  # constant along the axis
                    else:
                        values.append(booleanProcessor.orVar(
                            None, *[p.reshape(1) for p in picked]).reshape(()))
                columns.append(torch.stack(values, dim=0))
            reduced[name] = [columns]

        return reduced

    # Constraints whose operands may be quantified down to their shared
    # variables (``reduceToCommonGrounding``, the existential reading): counts,
    # count comparisons, entity selectors, queries and sums.  Operands of any
    # other constraint (ifL, andL, notL, ...), nested or at the head, keep one
    # row per tuple of their variables, i.e. the rule holds for all of them.
    EXISTENTIAL_PARENTS = (_CountBaseL, _AccumulatedCountBaseL, _CompareCountsBaseL,
                           iotaL, miotaL, queryL, sumL)

    def keepJointFor(self, lc, headLC):
        """``keep_joint`` for ``expandToJointGrounding`` while grounding ``lc``."""
        if headLC:
            return not isinstance(lc, self.EXISTENTIAL_PARENTS)
        return getattr(self, '_keep_joint', False)

    # Joint tables above this many rows are declined (the caller keeps the
    # previous behaviour) so a pathological formula cannot exhaust memory.
    JOINT_GROUNDING_MAX_ROWS = 3_000_000
    # Above this many rows the loss path also prunes non-protected variables,
    # keeping the top-k candidates per variable ranked by the product of their
    # unary evidence (an approximation that drops the candidates the current
    # predictions rank lowest); below it the table is exact.  Both knobs can
    # be set through environment variables for experiments.
    JOINT_GROUNDING_SOFT_PRUNE_ROWS = int(__import__('os').environ.get(
        'DOMIKNOWS_JOINT_SOFT_PRUNE_ROWS', 300_000))
    JOINT_GROUNDING_SOFT_PRUNE_TOPK = int(__import__('os').environ.get(
        'DOMIKNOWS_JOINT_SOFT_PRUNE_TOPK', 4))

    @staticmethod
    def expandToJointGrounding(useLcVariables, bindings, lcVariablesDns, prune=False,
                               logger=None, protect=(), keep_joint=False, objects=False,
                               allow_soft_prune=False):
        """Join operands enumerated over different variable tuples onto one table.

        ``reduceToCommonGrounding`` handles operands that share a variable by
        quantifying the others away.  A chain such as
        ``andL(A('a'), B('b'), C('c'), left('a','b'), left('b','c'))`` shares no
        variable across *all* operands, so the reduction declines and the
        row-wise combination that follows either raises a size mismatch (loss)
        or silently drops the constraint (verify).  This method builds the
        exact joint grounding instead: one row per tuple of the union of the
        operands' variables, every operand gathered onto those rows.

        Gate (so co-grounded and single-shared-variable formulas are untouched):
        at least two bound operands, differing variable sets, and no variable
        common to all of them.  Unbound operands must be scalars.

        ``prune`` (verify mode, hard 0/1 values) restricts each variable's
        domain to the candidates accepted by every unary operand bound to that
        variable alone; this is exact for boolean values and keeps the table
        small.  In loss mode the same pruning is applied only when the full
        table would exceed ``JOINT_GROUNDING_SOFT_PRUNE_ROWS``, and never to
        variables in ``protect`` (an enclosing entity selector's answer
        variable must keep one row group per object).
        ``keep_joint``: operands sharing a variable are joined too instead of
        being left to ``reduceToCommonGrounding``, whose existential reading
        is exact only when an existential encloses the constraint; set for a
        constraint nested in a plain connective, e.g. the ``andL`` of
        ``ifL(andL(r('a','b'), r('b','c')), r('a','c'))``.
        ``allow_soft_prune``: opt in to the top-k approximation for tables over
        ``JOINT_GROUNDING_SOFT_PRUNE_ROWS``.  Off by default so the join is
        exact (a hard decode must not lose a witness the predictions rank low);
        the loss interpreter turns it on for training only.
        ``objects`` (ILP construction): operands hold Gurobi variables, plain
        numbers or None rather than tensors, one single-value group per row.
        They are gathered onto the joint rows unchanged (rows a relation does
        not ground read as the constant 0) and no pruning is applied, so the
        joined table is exact; a table over the row budget is declined.
        Returns ``(operands, joined, binding)`` where ``binding`` is
        ``(joint_variable_names, LongTensor grid)`` describing the rows, so a
        parent entity selector can reduce the joined result to its answer
        variable.
        """
        bound = {n: bindings[n] for n in useLcVariables if n in bindings}
        if len(bound) < 2:
            return useLcVariables, False, None
        varSets = {n: set(b[0]) for n, b in bound.items()}
        # Compare the ordered variable tuples: ``left('a','b')`` next to
        # ``right('b','a')`` spans the same set but its rows run over (b, a),
        # and pairing the two row-wise evaluated right(a, b) instead.
        # (ILP objects only) the same tuple over different row lists still has to
        # be joined, e.g. a class variable repeated over expanded rows next to a
        # per-candidate selection.
        def spreads(name):
            rows = len(bound[name][1])
            groups = useLcVariables[name]
            return rows > 1 and len(groups) == 1 and len(groups[0]) == rows

        misaligned = objects and (len({
            tuple(tuple(k) for k in (b[1].tolist() if torch.is_tensor(b[1]) else b[1]))
            for b in bound.values()}) > 1 or any(spreads(n) for n in bound))
        if len({tuple(b[0]) for b in bound.values()}) < 2 and not misaligned:
            return useLcVariables, False, None
        # An operand spanning every variable (``left('b','c')`` next to
        # ``C('c')``) fixes the rows: align the others onto its grounding.
        # This is what relation expansion does at the top level; inside a
        # nested constraint the expansion does not re-ground the enclosing
        # constraint's variables, and without it the operands were combined
        # row-wise at different lengths and the formula silently failed.
        union = set().union(*varSets.values())
        spanning = next((n for n in bound if varSets[n] == union), None)
        if set.intersection(*varSets.values()) and spanning is None and not keep_joint:
            return useLcVariables, False, None  # reduceToCommonGrounding's case
        if all(len(v) < 2 for v in varSets.values()) and not misaligned:
            # Only plain per-entity variables (e.g. ``sameL(color, 'x', 'y')``
            # comparing each entity with itself): the historical row-wise
            # pairing is the intended semantics, not a Cartesian product.
            return useLcVariables, False, None
        for name, groups in useLcVariables.items():
            if name in bound:
                continue
            if not (groups and len(groups) == 1 and len(groups[0]) >= 1
                    and torch.is_tensor(groups[0][0]) and groups[0][0].numel() == 1):
                return useLcVariables, False, None

        # --- normalise every bound operand to (format, columns) ----------
        # loss format:   [[col, col, ...]]  one group, 1-D tensors over rows
        # verify format: [[v], [v], ...]    one group per row, scalar values
        normalised = {}
        sparse_rows = {}
        for name, groups in useLcVariables.items():
            if name not in bound:
                continue
            names, keys = bound[name]
            rows = len(keys)
            if objects:
                if (rows > 1 and len(groups) == 1 and len(groups[0]) == rows):
                    # One group holding a value per row (a selector's result).
                    groups = [[value] for value in groups[0]]
                if not (len(groups) == rows and all(g and len(g) == 1 for g in groups)):
                    return useLcVariables, False, None
                normalised[name] = ("object", [[g[0] for g in groups]])
                continue
            if (len(groups) == 1 and groups[0]
                    and all(torch.is_tensor(c) and c.dim() == 1 and c.numel() == rows
                            for c in groups[0])):
                normalised[name] = ("loss", [c for c in groups[0]])
            elif len(groups) == rows and all(g and len(g) == 1 for g in groups):
                # A sparse relation (e.g. distinct event pairs) has no
                # prediction for some tuples. Keep the keys aligned, then
                # exclude those tuples from every operand of the join.
                if any(g[0] is None for g in groups):
                    present = [g[0] is not None for g in groups]
                    values = [g[0] for g in groups if g[0] is not None]
                    if values and all(torch.is_tensor(v) and v.shape == (1,) for v in values):
                        zero = values[0].new_zeros(1)
                        col = torch.cat([g[0] if ok else zero for g, ok in zip(groups, present)])
                        normalised[name] = ("loss", [col])
                        sparse_rows[name] = present
                        continue
                try:
                    col = torch.stack([torch.as_tensor(g[0]) for g in groups])
                except Exception:
                    return useLcVariables, False, None
                normalised[name] = ("verify", [col])
            else:
                return useLcVariables, False, None

        joint = []
        for names, _ in bound.values():
            for v in names:
                if v not in joint:
                    joint.append(v)
        if any(v not in lcVariablesDns for v in joint):
            return useLcVariables, False, None
        domains = {v: len(lcVariablesDns[v]) for v in joint}
        if any(d == 0 for d in domains.values()):
            return useLcVariables, False, None
        # Operands can live on different devices (verify-mode values of a
        # nested orL/andL are stacked on CPU while predicate columns are on the
        # model device): move every column to one device, preferring an
        # accelerator.
        devices = [c.device for fmt, cols in normalised.values() if fmt != "object"
                   for c in cols]
        device = next((d for d in devices if d.type != "cpu"),
                      devices[0] if devices else torch.device("cpu"))
        normalised = {name: (fmt, cols if fmt == "object" else [c.to(device) for c in cols])
                      for name, (fmt, cols) in normalised.items()}

        # --- optional pruning by unary evidence -----------------------------
        # Per-variable evidence = product over unary operands (plain, or
        # re-grounded along a relation but constant on the other axis).
        # Verify mode (hard 0/1 values): keep candidates with evidence > 0.5,
        # exact.  Loss mode above the row budget: keep the top-k candidates
        # per variable by evidence (soft values), never touching ``protect``.
        allowed = {v: torch.ones(domains[v], dtype=torch.bool, device=device) for v in joint}
        # Dropping candidates a unary operand rejects is exact only when the
        # rows are read existentially / conjunctively; under ``keep_joint``
        # every tuple is a grounding (e.g. the rows where the premise of an
        # ifL is false count as satisfied), so the table stays complete.
        prune = prune and not keep_joint and not objects
        full_rows = 1
        for v in joint:
            full_rows *= domains[v]
        soft_prune = (allow_soft_prune and (not prune) and spanning is None and not objects
                      and full_rows > LogicalConstraintConstructor.JOINT_GROUNDING_SOFT_PRUNE_ROWS)
        protect = set(protect or ())
        if (prune and spanning is None) or soft_prune:
            evidence = {v: torch.ones(domains[v], dtype=torch.float32, device=device) for v in joint}
            for name, (fmt, cols) in normalised.items():
                names, keys = bound[name]
                dims = [domains[v] for v in names]
                if len(keys) != int(torch.tensor(dims).prod()):
                    continue
                key_t = torch.tensor(keys, dtype=torch.long, device=device).reshape(len(keys), len(names))
                for col in cols:
                    full = torch.zeros(dims, dtype=torch.float32, device=device)
                    full[tuple(key_t[:, i] for i in range(len(names)))] = col.float()
                    if len(names) == 1:
                        evidence[names[0]] = evidence[names[0]] * full
                        continue
                    for axis, v in enumerate(names):
                        first = full.movedim(axis, 0).reshape(full.shape[axis], -1)
                        if bool(torch.allclose(first, first[:, :1].expand_as(first))):
                            evidence[v] = evidence[v] * first[:, 0]
            topk = LogicalConstraintConstructor.JOINT_GROUNDING_SOFT_PRUNE_TOPK
            for v in joint:
                if v in protect:
                    continue
                if prune:
                    allowed[v] &= evidence[v] > 0.5
                else:
                    k = min(topk, domains[v])
                    keep = torch.topk(evidence[v], k).indices
                    mask = torch.zeros(domains[v], dtype=torch.bool, device=device)
                    mask[keep] = True
                    allowed[v] &= mask
        axes = [torch.nonzero(allowed[v]).reshape(-1) for v in joint]
        empty = any(a.numel() == 0 for a in axes)
        if empty:
            # No assignment can satisfy the unaries.  Keep the protected
            # variables' full domains (a selector needs one group per object)
            # and collapse the rest to a dummy index; every operand value on
            # these rows is forced to false below.
            axes = [torch.arange(domains[v], device=device) if v in protect
                    else torch.zeros(1, dtype=torch.long, device=device) for v in joint]
        total = 1
        for a in axes:
            total *= a.numel()
        if total > LogicalConstraintConstructor.JOINT_GROUNDING_MAX_ROWS:
            if logger is not None:
                logger.warning("joint grounding declined: %d rows over %s", total, joint)
            return useLcVariables, False, None
        grid = torch.cartesian_prod(*axes) if len(axes) > 1 else axes[0].reshape(-1, 1)
        grid = grid.reshape(-1, len(joint))
        if spanning is not None:
            joint = list(bound[spanning][0])
            span_keys = bound[spanning][1]
            grid = (span_keys.to(device) if torch.is_tensor(span_keys) else torch.tensor(
                [tuple(k) for k in span_keys], dtype=torch.long, device=device
            )).reshape(-1, len(joint))
            empty = False

        for name, present in sparse_rows.items():
            names, keys = bound[name]
            mask = torch.zeros([domains[v] for v in names], dtype=torch.bool, device=device)
            indices = torch.as_tensor(keys, dtype=torch.long, device=device)
            mask[tuple(indices.T)] = torch.tensor(present, device=device)
            grid = grid[mask[tuple(grid[:, joint.index(v)] for v in names)]]

        # --- gather every operand onto the joint rows ----------------------
        expanded = OrderedDict()
        for name, groups in useLcVariables.items():
            if name not in normalised:
                expanded[name] = groups
                continue
            fmt, cols = normalised[name]
            names, keys = bound[name]
            dims = [domains[v] for v in names]
            lookup = torch.full(dims, -1, dtype=torch.long, device=device)
            key_idx = torch.tensor(keys, dtype=torch.long, device=device).reshape(len(keys), len(names))
            lookup[tuple(key_idx[:, i] for i in range(len(names)))] = torch.arange(len(keys), device=device)
            rows_idx = lookup[tuple(grid[:, joint.index(v)] for v in names)]
            if empty:
                rows_idx = torch.full_like(rows_idx, -1)
            if fmt == "object":
                values = cols[0]
                expanded[name] = [[values[i] if i >= 0 else 0] for i in rows_idx.tolist()]
                continue
            valid = rows_idx >= 0
            safe = rows_idx.clamp(min=0)
            new_cols = []
            for col in cols:
                gathered = col[safe]
                gathered = torch.where(valid, gathered, torch.zeros_like(gathered))
                new_cols.append(gathered)
            if fmt == "loss":
                expanded[name] = [new_cols]
            else:
                col = new_cols[0]
                expanded[name] = [[col[i]] for i in range(col.numel())]
        return expanded, True, (tuple(joint), grid)

    @staticmethod
    def splitLossColumns(variable):
        """Tear a single batched group back into one group per row.

        Loss mode keeps a variable as one group of ``K`` ``[N]`` tensors. When a
        sibling variable ends up with multiple groups, every single-group
        variable has to be split along the row axis so all operands agree on the
        row count. All K columns must be split *in parallel* — splitting only
        column 0 would silently re-collapse a bare ``EnumConcept`` to its first
        class, which is the very defect this layout exists to avoid.

        A variable with *no* groups has no groundings, so there is nothing to
        split: return it unchanged. The caller's guard
        (``if useLcVariables[v] and len(...) > 1: continue``) only skips
        *multi-group* variables, so an empty one reaches here — and both this
        and the pre-refactor ``torch.split(useLcVariables[v][0][0], 1)`` raised
        IndexError on it. That is reachable whenever a constraint mentions a
        variable some data item cannot ground, e.g. the reversed-pair operand of
        a symmetry rule when only one direction of the pair exists.
        """
        if not variable:
            return variable

        group = variable[0]
        splits = [torch.split(column, 1) for column in group]
        rows = len(splits[0]) if splits else 0
        return [[column_split[row] for column_split in splits] for row in range(rows)]

    def addLossTovDns(self, loss, vDns):
        """Add loss tensor to vDns.
        
        Handles tensors of different sizes that occur when processing
        counting constraints (atLeastL, atMostL, exactL) wrapping sumL.
        These constraints produce scalar results while nested element-wise
        constraints produce multi-element tensors.
        """
        if loss and vDns:
            vDnsList = [
                v[0] for v in vDns
                if v and len(v) > 0 and v[0] is not None
            ]
            if not vDnsList:
                return vDns
            
            updatedVDns = []
            try:
                if len(vDnsList) > 1:
                    # Check if all tensors have the same size
                    sizes = []
                    for v in vDnsList:
                        if torch.is_tensor(v):
                            sizes.append(v.numel())
                        else:
                            sizes.append(1)
                    
                    if len(set(sizes)) > 1:
                        # Mixed sizes - flatten and concatenate instead of stacking
                        flat_tensors = []
                        for v in vDnsList:
                            if torch.is_tensor(v):
                                flat_tensors.append(v.flatten())
                            elif v is not None:
                                flat_tensors.append(torch.tensor([v], 
                                    device=self.current_device, 
                                    dtype=self._get_dtype(), 
                                    requires_grad=True))
                        if flat_tensors:
                            tsqueezed = torch.cat(flat_tensors, dim=0)
                        else:
                            return vDns
                    else:
                        # Same sizes - use original stacking logic
                        tStack = torch.stack(vDnsList, dim=1)
                        tsqueezed = torch.squeeze(tStack, dim=0)
                else:
                    tStack = vDnsList[0]
                    tsqueezed = torch.squeeze(tStack, dim=0) if torch.is_tensor(tStack) else tStack

            except (IndexError, RuntimeError, TypeError):
                # Fallback: try to concatenate flattened tensors
                flat_tensors = []
                for v in vDnsList:
                    if torch.is_tensor(v):
                        flat_tensors.append(v.flatten())
                    elif v is not None:
                        flat_tensors.append(torch.tensor([v], 
                            device=self.current_device, 
                            dtype=self._get_dtype(), 
                            requires_grad=True))
                if flat_tensors:
                    tsqueezed = torch.cat(flat_tensors, dim=0)
                else:
                    return vDns
        
            if torch.is_tensor(tsqueezed) and not len(tsqueezed.shape):
                tsqueezed = torch.unsqueeze(tsqueezed, 0)
                
            tList = [tsqueezed]
            updatedVDns.append(tList)
            
            return updatedVDns
        else:
            return vDns
    
    def eliminate_duplicate_columns(self, data_dict, rows_to_consider, data_dict_target):
        """Eliminates columns that have identical elements across specified rows."""
        if not rows_to_consider or not data_dict or not data_dict_target:
            return data_dict_target
        
        first_row = list(data_dict.values())[0]
        num_columns = len(first_row)
        
        columns_to_keep = []
        
        for col_idx in range(num_columns):
            column_values = []
            for row_name in rows_to_consider:
                if row_name in data_dict:
                    if col_idx >= len(data_dict[row_name]):
                        continue
                    column_values.append(data_dict[row_name][col_idx])
            
            unique_values = set(str(val) for val in column_values)
            if len(unique_values) < len(column_values):
                pass
            else:
                columns_to_keep.append(col_idx)
        
        result = OrderedDict()
        for row_name, row_data in data_dict_target.items():
            if len(row_data) == 1:
                try:
                    # A batched group may hold several class columns; filter the
                    # kept rows out of every one of them, not just the first.
                    result[row_name] = [[column[columns_to_keep] for column in row_data[0]]]
                except (TypeError, IndexError):
                    result[row_name] = [row_data[i] for i in columns_to_keep]
            else:
                result[row_name] = [row_data[i] for i in columns_to_keep]
        
        return result

    def constructLogicalConstrains(self, lc, booleanProcessor, m, dn, p, key=None,
                                   lcVariablesDns=None, lcVariables=None, headLC=False, 
                                   loss=False, sample=False, vNo=None, verify=False, label=None,
                                   circuit=False):
        """
        Construct logical constraints by processing concepts and variables.
        
        Args:
            lc: Logical constraint to construct
            booleanProcessor: Boolean processor for constraint operations
            m: Model (ILP model or None for loss/verify)
            dn: Root datanode
            p: Sample size (for sampling) or priority (for ILP)
            key: Key for accessing predictions
            lcVariablesDns: Dictionary mapping variable names to datanodes
            lcVariables: Dictionary mapping variable names to values/variables
            headLC: Whether this is a head constraint
            loss: Whether calculating loss
            sample: Whether generating samples
            vNo: Variable numbering counter [concept_counter, lc_counter]
            verify: Whether verifying constraints
            labels: Optional labels for the constraint
            circuit: Return stable leaf handles for an exact circuit backend
            
        Returns:
            For sample=True: (result, sampleInfo, lcVariablesSet, lcVariables)
            For verify=True and headLC=True: (result, lcVariables)
            Otherwise: (result, lcVariables)
        """
        if key == None:
            key = ""
            
        lcRepr = f'{lc.__class__.__name__} {lc.strEs()}'

        if lcVariablesDns == None:
            lcVariablesDns = OrderedDict()

        if lcVariables == None:
            lcVariables = OrderedDict()
            
        usedVariablesNames = set()
        # Which logical variables each candidate set ranges over, used to align
        # operands that were enumerated over different tuples (see
        # reduceToCommonGrounding).
        lcVariableBindings = OrderedDict()
        lcVariableVs = OrderedDict()

        if sample:
            sampleInfo = OrderedDict()
            lcVariablesSet = OrderedDict()
            
        if vNo == None:
            vNo = [1, 1]
        
        firstV = None
        integrate = False
        newVariables = {}

        iter_es = lc.e

        for eIndex, e in enumerate(iter_es):
            if isinstance(e, V):
                continue
            
            if isinstance(e, (Concept, LcElement, tuple)): 
                # Look ahead for variable names
                if eIndex + 1 < len(iter_es) and isinstance(iter_es[eIndex+1], V):
                    variable = iter_es[eIndex+1]
                else:
                    if isinstance(e, LogicalConstrain):
                        variable = V(name="_lc" + str(vNo[1]))
                        vNo[1] += 1
                    elif isinstance(e, tuple) and isinstance(e[0], CandidateSelection):
                        e[0].CandidateSelectionVariable = e[1]
                        e = e[0]
                        variable = V(name="_cs" + str(vNo[1]))
                        vNo[1] += 1
                    else:
                        if firstV == None:
                            variable = V(name="_x" + str(vNo[0]))
                            if not isinstance(lc, CandidateSelection):
                                firstV = variable.name
                            vNo[0] += 1
                        else:
                            variable = V(name="_x" + str(vNo[0]), v=(firstV,))
                            vNo[0] += 1
                    
                if variable.name:
                    variableName = variable.name
                else:
                    variableName = "V" + str(vNo[0])
                    vNo[0] += 1
                    
                if variableName in lcVariables:
                    newVariableName = "_x" + str(vNo[0])
                    vNo[0] += 1

                    lcVariablesDns[newVariableName] = lcVariablesDns[variableName]
                    # A re-bound variable ranges over the same rows as the original;
                    # carry the grounding binding so joint expansion can place it.
                    if variableName in lcVariableBindings:
                        lcVariableBindings[newVariableName] = lcVariableBindings[variableName]
                    elif variableName in (getattr(self, '_outer_bindings', None) or {}):
                        # Re-binding a variable of an enclosing constraint, as
                        # C('c') in andL(C('c'), ..., andL(C('c'), left('b', 'c'))):
                        # without its binding the operand cannot be joined and
                        # the nested formula silently evaluates False.
                        lcVariableBindings[newVariableName] = self._outer_bindings[variableName]
                    if variableName in lcVariableVs:
                        lcVariableVs[newVariableName] = lcVariableVs[variableName]

                    # When the current element is a Concept/tuple with a different concept
                    # than what the variable was originally bound to, we need to look up
                    # the NEW concept's ILP variables on the same datanodes rather than
                    # copying the old concept's values.
                    # E.g., in ifL(word('x'), exactL(people('x'), org('x'), ...)),
                    # people('x') should get <people>/ILP/x, not <word>/ILP/x values.
                    is_concept_tuple = isinstance(e, tuple) and len(e) >= 1 and isinstance(e[0], Concept)
                    if is_concept_tuple:
                        conceptName = e[0].name
                        xPkey = '<' + conceptName + ">" + key
                        dnsList = lcVariablesDns[variableName]
                        vDns = []
                        if sample:
                            sampleInfoForVariable = []

                        for dns in dnsList:
                            _vDns = []
                            if sample:
                                _sampleInfoForVariable = []

                            for _dn in dns:
                                if not _dn:
                                    _vDns.append(None)
                                    continue

                                if isinstance(e[0], EnumConcept) and e[2] == None:
                                    eList = e[0].enum
                                    for i, _ in enumerate(eList):
                                        eT = (e[0].name, i, i)
                                        if sample:
                                            vDn, vDnSampleInfo = self.getMLResult(_dn, xPkey, eT, p, loss=loss, sample=sample, circuit=circuit, concept=e[0])
                                            _sampleInfoForVariable.append(vDnSampleInfo)
                                        else:
                                            vDn = self.getMLResult(_dn, xPkey, eT, p, loss=loss, sample=sample, circuit=circuit, concept=e[0])
                                        _vDns.append(vDn)
                                elif isinstance(e[0], EnumConcept) and e[2] != None:
                                    eT = (e[0].name, e[2], e[2])
                                    if sample:
                                        vDn, vDnSampleInfo = self.getMLResult(_dn, xPkey, eT, p, loss=loss, sample=sample, circuit=circuit, concept=e[0])
                                        _sampleInfoForVariable.append(vDnSampleInfo)
                                    else:
                                        vDn = self.getMLResult(_dn, xPkey, eT, p, loss=loss, sample=sample, circuit=circuit, concept=e[0])
                                    _vDns.append(vDn)
                                else:
                                    eT = (conceptName, 1, 0)
                                    if sample:
                                        vDn, vDnSampleInfo = self.getMLResult(_dn, xPkey, eT, p, loss=loss, sample=sample, circuit=circuit, concept=e[0])
                                        _sampleInfoForVariable.append(vDnSampleInfo)
                                    else:
                                        vDn = self.getMLResult(_dn, xPkey, eT, p, loss=loss, sample=sample, circuit=circuit, concept=e[0])
                                    _vDns.append(vDn)

                            vDns.append(_vDns)
                            if sample:
                                sampleInfoForVariable.append(_sampleInfoForVariable)

                        if vDns and loss and not sample:
                            columns = self.stackLossColumns(vDns, self.lossVariableWidth(e))
                            if columns is not None:
                                lcVariables[newVariableName] = columns
                            else:
                                for v in vDns:
                                    if v[0] != None and torch.is_tensor(v[0]):
                                        v[0] = torch.unsqueeze(v[0], 0)
                                lcVariables[newVariableName] = vDns
                        else:
                            lcVariables[newVariableName] = vDns

                        if sample:
                            sampleInfo[newVariableName] = sampleInfoForVariable
                    else:
                        lcVariables[newVariableName] = lcVariables[variableName]
                    usedVariablesNames.add(newVariableName)

                elif isinstance(e, (Concept, tuple)):
                    # Get dataNode candidates 
                    result = getCandidates(dn, e, variable, lcVariablesDns, lc, self.myLogger, integrate=integrate)
                    
                    # Handle None result
                    if result is None or result[0] is None:
                        continue
                    
                    # Unpack result - now returns 3 values with expansion info
                    dnsList, referedVariables, expansionInfo = result
                    
                    lcVariablesDns[variableName] = dnsList

                    lcVariableVs[variableName] = variable
                    binding = self.groundingBinding(variable, dnsList, lcVariablesDns)
                    if binding is not None:
                        lcVariableBindings[variableName] = binding
                    self._recordRelationArguments(variableName, binding)

                    # Apply expansion to lcVariables if expansion occurred
                    if expansionInfo is not None:
                        mapping = expansionInfo['mapping']
                        expanded_vars = expansionInfo['expanded_vars']
                        
                        # Expand all lcVariables entries that match the pre-expansion
                        # group count — not only those from lcVariablesDns.
                        # Nested constraint results (e.g. existsL output stored as _lc1)
                        # live only in lcVariables and must also be realigned when
                        # a sibling variable triggers expansion (issue #377).
                        pre_expansion_len = max(idx for idx, _ in mapping) + 1 if mapping else 0
                        vars_to_expand = set(expanded_vars)
                        for var_name in list(lcVariables.keys()):
                            if var_name in vars_to_expand:
                                continue
                            old_structure = lcVariables[var_name]
                            if old_structure and len(old_structure) == pre_expansion_len:
                                vars_to_expand.add(var_name)
                        
                        self.myLogger.info(f"Applying expansion to lcVariables for: {vars_to_expand}")

                        # Expansion re-grounds earlier variables onto this one's
                        # candidate rows, so they inherit its grounding too.
                        if binding is not None:
                            for var_name in vars_to_expand:
                                lcVariableBindings[var_name] = binding

                        for var_name in vars_to_expand:
                            if var_name not in lcVariables:
                                continue
                            
                            old_structure = lcVariables[var_name]
                            if not old_structure:
                                continue

                            batched = self.expandBatchedGroup(old_structure, mapping, pre_expansion_len)
                            if batched is not None:
                                lcVariables[var_name] = batched
                                continue
                            
                            new_structure = []
                            for orig_group_idx, item_idx in mapping:
                                if orig_group_idx < len(old_structure):
                                    old_group = old_structure[orig_group_idx]
                                    if old_group:
                                        # When replicating a variable during expansion,
                                        # handle cases where source group size differs from expansion.
                                        # If source group has only 1 item, replicate it.
                                        # Otherwise try to use item_idx if in bounds.
                                        if isinstance(old_group, list):
                                            if len(old_group) == 1:
                                                # Single item - replicate for all expanded positions
                                                new_structure.append([old_group[0]])
                                            elif item_idx < len(old_group):
                                                # Item exists at this index - use it
                                                new_structure.append([old_group[item_idx]])
                                            else:
                                                # Index out of bounds - replicate first item
                                                new_structure.append([old_group[0]])
                                        else:
                                            # Not a list - wrap it
                                            new_structure.append([old_group])
                                    else:
                                        new_structure.append([None])
                                else:
                                    new_structure.append([None])
                            
                            lcVariables[var_name] = new_structure
                            self.myLogger.info(f"  {var_name}: {len(old_structure)} → {len(new_structure)} entries")
                                
                    if isinstance(lc, CandidateSelection):
                        continue
                    
                    if len(referedVariables) == 1:
                        referedVariable = referedVariables.pop()
                        
                        if referedVariable.startswith('p'):
                            if referedVariable not in newVariables:
                                newVariables[referedVariable] = set()
                            newVariables[referedVariable].add(variableName)

                    # Get ILP variables/values from collected DataNodes
                    conceptName = e[0].name
                    vDns = []
                    if sample:
                        sampleInfoForVariable = []
                    xPkey = '<' + conceptName + ">" + key

                    for dns in dnsList:
                        _vDns = []
                        if sample:
                            _sampleInfoForVariable = []
                            
                        for _dn in dns:
                            if not _dn:
                                vDn = None
                                _vDns.append(vDn)
                                continue

                            if isinstance(e[0], EnumConcept) and e[2] == None:
                                eList = e[0].enum
                                for i, _ in enumerate(eList):
                                    eT = (e[0].name, i, i)
                                    if sample:
                                        vDn, vDnSampleInfo = self.getMLResult(_dn, xPkey, eT, p, loss=loss, sample=sample, circuit=circuit, concept=e[0])
                                        _sampleInfoForVariable.append(vDnSampleInfo)
                                    else:
                                        vDn = self.getMLResult(_dn, xPkey, eT, p, loss=loss, sample=sample, circuit=circuit, concept=e[0])
                                    
                                    if type(lc).__name__ == "fixedL":
                                        vDn = self.fixedLSupport(_dn, conceptName, vDn, i, m)
                                        
                                    _vDns.append(vDn)
                            elif isinstance(e[0], EnumConcept) and e[2] != None:
                                eT = (e[0].name, e[2], e[2])
                                
                                if sample:
                                    vDn, vDnSampleInfo = self.getMLResult(_dn, xPkey, eT, p, loss=loss, sample=sample, circuit=circuit, concept=e[0])
                                    _sampleInfoForVariable.append(vDnSampleInfo)
                                else:
                                    vDn = self.getMLResult(_dn, xPkey, eT, p, loss=loss, sample=sample, circuit=circuit, concept=e[0])
                                
                                if type(lc).__name__ == "fixedL":
                                    self.fixedLSupport(_dn, conceptName, vDn, e[2], m)
                                    
                                vDn = _vDns.append(vDn)
                            else:
                                eT = (conceptName, 1, 0)
                                if sample:
                                    vDn, vDnSampleInfo = self.getMLResult(_dn, xPkey, eT, p, loss=loss, sample=sample, circuit=circuit, concept=e[0])
                                    _sampleInfoForVariable.append(vDnSampleInfo)
                                else:
                                    vDn = self.getMLResult(_dn, xPkey, eT, p, loss=loss, sample=sample, circuit=circuit, concept=e[0])
                                
                                if type(lc).__name__ == "fixedL":
                                    self.fixedLSupport(_dn, conceptName, vDn, 1, m)
                                        
                                vDn = _vDns.append(vDn)
                        
                        vDns.append(_vDns)
                        
                        if sample:
                            sampleInfoForVariable.append(_sampleInfoForVariable)
                        
                    # Store values/variables
                    if vDns and loss and not sample:
                        columns = self.stackLossColumns(vDns, self.lossVariableWidth(e))
                        if columns is not None:
                            lcVariables[variableName] = columns
                        else:
                            for v in vDns:
                                if v[0] != None and torch.is_tensor(v[0]):
                                    v[0] = torch.unsqueeze(v[0], 0)

                            lcVariables[variableName] = vDns
                    else:
                        lcVariables[variableName] = vDns
                    
                    if sample:
                        sampleInfo[variableName] = sampleInfoForVariable
                        
                    usedVariablesNames.add(variableName)
                
                if isinstance(e, LcElement):

                    if isinstance(e, CandidateSelection):
                        lcVariablesDnsNew = self.constructLogicalConstrains(
                            e, booleanProcessor, m, dn, p, key=key, 
                            lcVariablesDns=lcVariablesDns, lcVariables=lcVariables, 
                            headLC=False, loss=loss, sample=sample, vNo=vNo, verify=verify, label=label,
                            circuit=circuit)
                         
                        lcVariablesDns = lcVariablesDnsNew
                        vDns = None
                        if lcVariablesDns:
                            length_of_list = len(next(iter(lcVariablesDns.values())))

                            if sample:
                                vDns = [[torch.ones(p, device=self.current_device, requires_grad=False, dtype=torch.bool)] for _ in range(length_of_list)]
                            elif loss:
                                vDns = [[torch.zeros(length_of_list, device=self.current_device, requires_grad=True, dtype=self._get_dtype())]]
                                vDns = self.addLossTovDns(loss, vDns)
                            else:
                                vDns = [[1] for _ in range(length_of_list)]
                                   
                    if isinstance(e, LogicalConstrain):
                        self.myLogger.info('Processing Nested %r - %s'%(e, e.strEs()))
                        _prev_outer = getattr(self, '_outer_bindings', None)
                        self._outer_bindings = ChainMap(lcVariableBindings, _prev_outer or {})

                        if sample:
                            vDns, sampleInfoLC, lcVariablesLC, lcVariableUpdated = self.constructLogicalConstrains(
                                e, booleanProcessor, m, dn, p, key=key, 
                                lcVariablesDns=lcVariablesDns, lcVariables=lcVariables, 
                                headLC=False, loss=loss, sample=sample, vNo=vNo, verify=verify,
                                circuit=circuit)
                            sampleInfo = {**sampleInfo, **sampleInfoLC}
                            lcVariablesSet = {**lcVariablesSet, **lcVariablesLC}
                            lcVariables = lcVariableUpdated 
                            self._outer_bindings = _prev_outer
                        else:
                            self._pending_joint_binding = None
                            _prev_protected = getattr(self, '_protected_variables', ())
                            if isinstance(lc, (iotaL, miotaL)) and getattr(lc, 'selection_variable', None):
                                self._protected_variables = tuple(_prev_protected) + (lc.selection_variable,)
                            # Under a plain connective (ifL, notL, andL, ...) the
                            # nested constraint's variables stay free: it must
                            # keep one row per tuple, not be quantified down to
                            # its shared variables (exact only under an
                            # existential parent).
                            _prev_keep_joint = getattr(self, '_keep_joint', False)
                            self._keep_joint = not isinstance(lc, self.EXISTENTIAL_PARENTS)
                            vDns, lcVariableUpdated = self.constructLogicalConstrains(
                                e, booleanProcessor, m, dn, p, key=key, 
                                lcVariablesDns=lcVariablesDns, lcVariables=lcVariables,
                                headLC=False, loss=loss, sample=sample, vNo=vNo, verify=verify,
                                circuit=circuit)
                            self._keep_joint = _prev_keep_joint
                            self._protected_variables = _prev_protected
                            self._outer_bindings = _prev_outer
                            if getattr(self, '_pending_joint_binding', None) is not None:
                                # The nested constraint was grounded on a joint
                                # table; its rows are described by this binding.
                                lcVariableBindings[variableName] = self._pending_joint_binding
                                self._pending_joint_binding = None
                            
                            # Ensure vDns has the correct structure
                            if verify and not loss and not sample:
                                # Flatten the nested structure for counting
                                flattened_vDns = []
                                for row in vDns:
                                    if isinstance(row, list):
                                        for item in row:
                                            if isinstance(item, list):
                                                for subitem in item:
                                                    flattened_vDns.append([subitem])
                                            else:
                                                flattened_vDns.append([item])
                                    else:
                                        flattened_vDns.append([row])
                                if flattened_vDns:
                                    vDns = flattened_vDns
                            
                            vDns = self.addLossTovDns(loss, vDns)
                            lcVariables = lcVariableUpdated

                    if vDns == None:
                        self.myLogger.warning('Not found data for %s(%s) nested Logical Constraint required to build %s(%s) - skipping it'%(e.lcName,e,lc.lcName,lc))
                        return None
                        
                    countValid = sum(1 for sublist in vDns if sublist and any(elem is not None for elem in sublist))
                    self.myLogger.info('Size of candidate list returned by %s(%s) nested Logical Constraint is %i of which %i is not None'%(e.lcName,e,len(vDns),countValid))
                    lcVariables[variableName] = vDns   
                    usedVariablesNames.add(variableName)    
            elif isinstance(e, (int, str)):
                pass
            else:
                self.myLogger.error('Logical Constraint %s has incorrect element %s'%(lc,e))
                return None

        for referedVariable in newVariables:
            refVarSet = newVariables[referedVariable]
            refVarSet.add(referedVariable)  
            lcVariables = self.eliminate_duplicate_columns(lcVariablesDns, refVarSet, lcVariables)

        useLcVariables = {k: v for k, v in lcVariables.items() if k in usedVariablesNames}

        isEntitySelector = isinstance(lc, (iotaL, miotaL))
        if isEntitySelector:
            self.fillPathBindings(useLcVariables, lcVariableVs,
                                  lcVariablesDns, lcVariableBindings,
                                  outer=getattr(self, '_outer_bindings', None))
            self.fillNestedPathBindings(useLcVariables, lcVariableVs,
                                        lcVariablesDns, lcVariableBindings)
            useLcVariables = self.reduceSelectorToPrimaryGrounding(
                lc, useLcVariables, lcVariableBindings, booleanProcessor, m)

        if isinstance(lc, CandidateSelection):
            return lc(lcVariablesDns, keys=lc.CandidateSelectionVariable)
        elif sample:
            lcVariablesSet[lc] = useLcVariables
            return lc(m, booleanProcessor, useLcVariables, headConstrain=headLC, integrate=integrate, **({"label": label} if isinstance(lc, sumL) else {})), sampleInfo, lcVariablesSet, lcVariables
        else:
            joined = False
            if not sample and not isEntitySelector:
                # Align operands enumerated over different variable tuples
                # before combining them (no-op when they are co-grounded).
                # ILP construction carries Gurobi variables, joined as objects.
                self.fillPathBindings(useLcVariables, lcVariableVs,
                                      lcVariablesDns, lcVariableBindings,
                                      outer=getattr(self, '_outer_bindings', None))
                self.fillNestedPathBindings(useLcVariables, lcVariableVs,
                                            lcVariablesDns, lcVariableBindings)
                useLcVariables, joined, joint_binding = self.expandToJointGrounding(
                    useLcVariables, lcVariableBindings, lcVariablesDns,
                    prune=(verify and not loss), logger=self.myLogger,
                    protect=getattr(self, '_protected_variables', ()),
                    keep_joint=self.keepJointFor(lc, headLC),
                    objects=not (loss or verify or circuit),
                    allow_soft_prune=not getattr(self, '_exact_grounding', False))
                self._pending_joint_binding = (
                    joint_binding if joined
                    else self.commonGroundingBinding(useLcVariables, lcVariableBindings))
            if loss and not isEntitySelector:
                if not joined:
                    useLcVariables = self.reduceToCommonGrounding(
                        useLcVariables, lcVariableBindings, booleanProcessor)

                slpitT = False
                for v in useLcVariables:
                    if useLcVariables[v] and len(useLcVariables[v]) > 1:
                        slpitT = True
                        break
                    
                if slpitT:
                    for v in useLcVariables:
                        if useLcVariables[v] and len(useLcVariables[v]) > 1:
                            continue
                         
                        useLcVariables[v] = self.splitLossColumns(useLcVariables[v])

            try:
                from domiknows.solver.explanation.evidence import begin_operator, record_evaluation
            except (ImportError, ModuleNotFoundError):
                begin_operator = lambda m: None
                record_evaluation = lambda *a, **kw: None
            row_start = begin_operator(m)
            result = lc(m, booleanProcessor, useLcVariables, headConstrain=headLC, integrate=integrate, **({"label": label} if isinstance(lc, sumL) else {}))
            record_evaluation(lc, lcVariablesDns, useLcVariables, result,
                              head=headLC, model=m, row_start=row_start,
                              grounding=getattr(self, '_pending_joint_binding', None))
            if isEntitySelector and not (loss or verify or circuit):
                self._pending_joint_binding = self.selectorResultBinding(
                    lc, useLcVariables, lcVariableBindings, result)
            if verify and headLC:
                # The verifier reads the ifL premise row by row next to the
                # result, so hand it the operands on the rows actually used.
                return result, useLcVariables
            return result, lcVariables
