import torch
from collections import OrderedDict, namedtuple
from time import perf_counter, perf_counter_ns
import re
from contextlib import contextmanager
from itertools import count

from domiknows.graph.logicalConstrain import sumL

from .dataNodeConfig import dnConfig

from ordered_set import OrderedSet

from domiknows import getRegrTimer_logger, getProductionModeStatus, graph, setup_logger
from domiknows.solver import ilpOntSolverFactory
from domiknows.utils import getDnSkeletonMode
from domiknows.graph.relation import Contains

from domiknows.solver.lossCalculator import LossCalculator
from domiknows.solver.sampleLossCalculator import SampleLossCalculator
from domiknows.solver.logicalConstraintVerifier import LogicalConstraintVerifier

from .property import Property
from .concept import Concept, EnumConcept

import graphviz

from sklearn import metrics

# For your DataNode logging setup:
_DataNode__Logger = setup_logger(dnConfig, 'datanode.log')

# For DataNodeBuilder - create separate config or use same handler
datanode_builder_config = dnConfig.copy() if dnConfig else {}
datanode_builder_config['log_name'] = 'dataNodeBuilder'
_DataNodeBuilder__Logger = setup_logger(datanode_builder_config, 'datanode.log')

_DataNodeBuilder__Logger.info('--- Starting new run ---')

class DataNode:
    """
    Represents a single data instance in a graph with relation links to other data nodes.

    Attributes:
        - myBuilder (DatanodeBuilder): DatanodeBuilder used to construct this datanode.
        - instanceID (various): The data instance ID (e.g., paragraph number, sentence number).
        - instanceValue (various): Optional value of the instance (e.g., text, bitmap).
        - ontologyNode (Node): Reference to the node in the ontology graph.
        - graph (Graph): Graph to which the DataNode belongs.
        - relationLinks (dict): Dictionary mapping relation name to RelationLinks.
        - impactLinks (dict): Dictionary with dataNodes impacting this dataNode.
        - attributes (dict): Dictionary with node's attributes.
        - current_device (str): The current device being used ('cpu' or 'cuda').
        - gurobiModel (NoneType): Placeholder for Gurobi model.
        - myLoggerTime (Logger): Logger for time measurement.
    """
    _ids = count(1)

    def __init__(self, myBuilder = None, instanceID = None, instanceValue = None, ontologyNode = None, graph = None, relationLinks = {}, attributes = {}):
        """Initialize a DataNode instance.

        Args:
            myBuilder (DatanodeBuilder): DatanodeBuilder used to construct this datanode.
            instanceID (various): The data instance ID.
            instanceValue (various): Optional value of the instance.
            ontologyNode (Node): Reference to the node in the ontology graph.
            graph (Graph): Graph to which the DataNode belongs.
            relationLinks (dict): Dictionary mapping relation name to RelationLinks.
            attributes (dict): Dictionary with node's attributes.

        Attributes:
            myBuilder (DatanodeBuilder): DatanodeBuilder used to construct this datanode.
            instanceID (various): The data instance ID.
            instanceValue (various): Optional value of the instance.
            ontologyNode (Node): Reference to the node in the ontology graph.
            graph (Graph): Graph to which the DataNode belongs.
            relationLinks (dict): Dictionary mapping relation name to RelationLinks.
            impactLinks (dict): Dictionary with dataNodes impacting this dataNode.
            attributes (dict): Dictionary with node's attributes.
            current_device (str): The current device being used ('cpu' or 'cuda').
            gurobiModel (NoneType): Placeholder for Gurobi model.
            myLoggerTime (Logger): Logger for time measurement.
        """
        self.id = next(self._ids)
        self.myBuilder = myBuilder                       # DatanodeBuilder used to construct this datanode
        self.instanceID = instanceID                     # The data instance id (e.g. paragraph number, sentence number, phrase  number, image number, etc.)
        self.instanceValue = instanceValue               # Optional value of the instance (e.g. paragraph text, sentence text, phrase text, image bitmap, etc.)
        self.ontologyNode = ontologyNode                 # Reference to the node in the ontology graph (e.g. Concept) which is the type of this instance (e.g. paragraph, sentence, phrase, etc.)

        if ontologyNode is not None:
            self.graph = self.ontologyNode.sup
            if graph is not None:
                self.graph = graph

        if relationLinks:
            self.relationLinks = relationLinks           # Dictionary mapping relation name to RelationLinks
        else:
            self.relationLinks = {}

        self.impactLinks = {}                            # Dictionary with dataNodes impacting this dataNode by having it as a subject of its relation

        if attributes:
            self.attributes = attributes                 # Dictionary with node's attributes
        else:
            self.attributes = {}

        self.current_device = 'cpu'
        if torch.cuda.is_available():
            if torch.cuda.device_count() > 1:
                self.current_device = 'cuda:1'
            else:
                self.current_device = 'cuda' if torch.cuda.is_available() else 'cpu'
                
        self.current_dtype = torch.float32

        self.gurobiModel = None

        self.myLoggerTime = getRegrTimer_logger()
        
    conceptsMap = {}
    @classmethod
    def clear(cls):
        """Clear DataNode class state.
        
        This method resets the class-level ID counter and clears any cached
        state to ensure clean state for testing and other scenarios where 
        DataNode instances need to be reset.
        """
        cls._ids = count(1)
        cls.conceptsMap = {}

    def __eq__(self, other):
        """Two DataNodes are equal if they carry the same numerical id."""
        return isinstance(other, DataNode) and self.id == other.id

    def __hash__(self):
        """Hash on the immutable id so the object is usable in sets / dicts."""
        return hash(self.id)
    
    class DataNodeError(Exception):
        """Exception raised for DataNode-related errors."""
        pass

    def __str__(self):
        """Return the string representation of the DataNode object.

        Returns:
            str: String representation of the instance.
        """
        if self.instanceValue:
            return self.instanceValue
        else:
            return '{} {}'.format(self.ontologyNode.name, self.instanceID)

    def __repr__(self):
        """Return the unambiguous string representation of the DataNode object.

        Returns:
            str: Unambiguous string representation of the instance.
        """
        if self.instanceValue:
            return self.instanceValue
        else:
            return '{} {}'.format(self.ontologyNode.name, self.instanceID)

    def __reprDeep__(self, strRep=""):
        """Return the deep string representation of the DataNode object including its relations.

        Args:
            strRep (str): Accumulated string representation.

        Returns:
            str: Deep string representation of the instance.
        """
        rel = [*self.getRelationLinks().keys()]
        if 'contains' in rel:
            rel.remove('contains')

        relString = None
        if len(rel) > 0:
            relString = ' (' + str(rel) + ')'

        if relString:
            strRep += self.ontologyNode.name + str(rel)
        else:
            strRep += self.ontologyNode.name

        childrenDns = {}
        for cDn in self.getChildDataNodes():
            if cDn.getOntologyNode().name not in childrenDns:
                childrenDns[cDn.getOntologyNode().name] = []
            childrenDns[cDn.getOntologyNode().name].append(cDn)

        strRep += '\n'
        for childType in childrenDns:
            strRep += '\t' + childrenDns[childType][0].__repr__(strRep)

        return strRep

    def getInstanceID(self):
        """Get the instance ID of the DataNode object.

        Returns:
            various: Instance ID of the DataNode object.
        """
        return self.instanceID

    def getInstanceValue(self):
        """Get the instance value of the DataNode object.

        Returns:
            various: Instance value of the DataNode object.
        """
        return self.instanceValue

    def getOntologyNode(self):
        """Get the ontology node related to the DataNode object.

        Returns:
            Node: Ontology node related to the DataNode object.
        """
        return self.ontologyNode

    def visualize(self, filename: str, inference_mode="ILP", include_legend=False, open_image=False):
        """Visualize the current DataNode instance and its attributes.

        This method creates a graph visualization using the Graphviz library. The
        visualization includes attributes and relationships.

        Args:
            filename (str): The name of the file where the Graphviz output will be stored.
            inference_mode (str, optional): The mode used for inference ("ILP" by default).
            include_legend (bool, optional): Whether or not to include a legend in the visualization.
            open_image (bool, optional): Whether or not to automatically open the generated image.

        Raises:
            Exception: If the specified inference_mode is not found in the DataNode.

        """
        if include_legend:
            # Build Legend subgraph
            legend = graphviz.Digraph(name='cluster_legend',comment='Legend')
            legend.attr('node', shape='rectangle')
            legend.attr(label="Legend")
            legend.node('Attribute')

            legend.attr('node', shape='diamond')
            legend.node('Decision')

            legend.attr('node', shape='oval')
            legend.node('Concept')
        # ----
        g = graphviz.Digraph(name='cluster_main')

        # Root node
        root_id = self.ontologyNode.name
        g.node(root_id)

        g.attr('node', shape = 'rectangle')
        for attribute_name, attribute in self.getAttributes().items():
            # Visualize all attributes which are not a relation
            attr_node_id = str(attribute_name)

            if attribute_name.endswith('.reversed'):
                continue
            elif re.match(r'^<.*>$', attribute_name):
                if attribute.shape[0] != 2:
                    print('WARNING: We currently only support visualization for binary decisions.')
                    continue

                label = self.getAttribute(f'{attribute_name}/label').item()
                if inference_mode.lower() == "ilp":
                    prediction = self.getAttribute(f"{attribute_name}/ILP")
                    if prediction is None:
                        raise Exception(f'inference_mode=\"{inference_mode}\" could not be found in the DataNode')
                else:
                    # Extract decision
                    decisions = self.getAttribute(f"{attribute_name}/local/{inference_mode}")
                    if decisions is None:
                        raise Exception(f'inference_mode=\"{inference_mode}\" could not be found in the DataNode')
                    prediction = decisions[1]

                g.attr('node', shape='diamond')
                g.node(attr_node_id, f'{attribute_name[1:-1]}\nlabel={label}\nprediction={prediction.item():.2f}')
                g.edge(root_id, attr_node_id)
                g.attr('node', color='black')
            elif re.match(r'^<.*>(/.*)+', attribute_name):
                #print(f'Filtered {attribute_name}')
                continue
            else:
                # Normal nodes
                g.attr('node', shape='rectangle')

                # Format attribute
                attr_str = str(attribute)
                if isinstance(attribute, torch.Tensor):
                    attr_str = f'<tensor of shape {list(attribute.shape)}>'

                g.node(attr_node_id, f'{attribute_name}: {attr_str}')
                g.edge(root_id, attr_node_id)

        main_graph = graphviz.Digraph()
        if include_legend:
            main_graph.subgraph(legend)
        main_graph.subgraph(g)

        main_graph.render(filename, format='png', view=open_image)

    # --- Attributes methods

    def getAttributes(self):
        """Get all attributes of the DataNode.

        Returns:
            dict: Dictionary containing all attributes of the DataNode.
        """
        return self.attributes

    def hasAttribute(self, key):
        """Check if the DataNode has a specific attribute.

        Args:
            key (str): The key of the attribute to check for.

        Returns:
            bool: True if the attribute exists, False otherwise.
        """
        # Your code for checking attribute existence
        # ...
        return False

    def _get_matching_keys(self, data_map, word):
        """
        Returns all map keys where the last element of the path matches the given word.
        
        Args:
            data_map (dict): Dictionary with path-like keys
            word (str): Word to match against the last path element
            
        Returns:
            list: List of matching keys
        """
        matching_keys = []
        
        for key in data_map.keys():
            # Split the key by '/' and get the last element and remove < > if present in any part
            path_parts = key.split('/')
            path_parts = [part[1:-1] if part.startswith('<') and part.endswith('>') else part for part in path_parts]   
            if path_parts and path_parts[-1] == word:
                matching_keys.append(key)
        
        return matching_keys

    def getAttribute(self, *keys):
        """Retrieve a specific attribute using a key or a sequence of keys.

        The method accepts multiple keys in the form of positional arguments,
        combining them to identify the attribute to retrieve.

        Args:
            *keys (str or tuple or Concept): The key(s) to identify the attribute.

        Returns:
            object: The value of the attribut   e if it exists, or None otherwise.
        """
        key = ""
        keyBis  = ""
        index = None
        last =  ""

        conceptFound = False
        for _, kConcept in enumerate(keys):
            if key != "":
                key = key + "/"
                keyBis = keyBis + "/"

            # remove "/" from beginning of kConcept if present
            if isinstance(kConcept, str) and kConcept.startswith("/"):
                kConcept = kConcept[1:]
                
            # Handle different way of representing concept in the key list
            if isinstance(kConcept, str): # Concept name
                conceptForK = None
                if not conceptFound:
                    conceptForK = self.findConcept(kConcept) # Find concept

                if not conceptFound and conceptForK is not None:
                    conceptFound = True
                    if isinstance(conceptForK, tuple):
                        key = key + '<' + conceptForK[0].name +'>'
                        index = conceptForK[2]
                        keyBis = keyBis + kConcept
                        last = conceptForK[0].name
                    else:
                        key = key + '<' + kConcept +'>'
                        keyBis = keyBis + kConcept
                        last = kConcept
                else:
                    key = key + kConcept
                    keyBis = keyBis + kConcept
                    last = kConcept
            elif isinstance(kConcept, tuple): # Concept represented as tuple
                conceptFound = True
                key = key + '<' + kConcept[0].name +'>'
                keyBis = keyBis + kConcept[0].name
                last
            elif isinstance(kConcept, Concept): # Just concept
                conceptFound = True
                key = key + '<' + kConcept.name +'>'
                keyBis = keyBis + kConcept.name
                last = kConcept.name

        # Use key and keyBis to get the dn attribute
        if key in self.attributes:
            if index is None:
                return self.attributes[key]
            else:
                return self.attributes[key][index]
        elif keyBis in self.attributes:
            if index is None:
                return self.attributes[keyBis]
            else:
                return self.attributes[keyBis][index]
        elif "rootDataNode" in self.attributes or "variableSet" in self.attributes:
            if "rootDataNode" in self.attributes:
                rootDataNode = self.attributes["rootDataNode"]
                keyInVariableSet = self.ontologyNode.name + "/" + key

                if "variableSet" in rootDataNode.attributes:
                    if keyInVariableSet in rootDataNode.attributes["variableSet"]:
                        return rootDataNode.attributes["variableSet"][keyInVariableSet][self.instanceID]
                    elif "propertySet" in rootDataNode.attributes and keyInVariableSet in rootDataNode.attributes["propertySet"]:
                        return rootDataNode.attributes["propertySet"][keyInVariableSet][self.instanceID]
            elif "variableSet" in self.attributes:
                if key in self.attributes["variableSet"]:
                    return self.attributes["variableSet"][key]
                elif "propertySet" in self.attributes and key in self.attributes["propertySet"]:
                    return self.attributes["propertySet"][key]

        keys = self._get_matching_keys(self.attributes, last)
        if keys:
            key = keys[0]
            return self.attributes[key]
            
        return None

    # --- Relation Link methods

    def getRelationLinks(self, relationName = None, conceptName = None):
        """Retrieve relation links for a given relation and concept name.

        This method retrieves relation links based on the relation name and/or
        the concept name. It supports the flexibility to look up based on either
        just a relation name, just a concept name, or both. If neither is given,
        it returns all relation links.

        Args:
            relationName (str or None): The name of the relation to filter by. If None, no filtering is done based on the relation name.
            conceptName (str or None): The name of the concept to filter by. If None, no filtering is done based on the concept name.

        Returns:
            list: A list of DataNodes that match the given relation and concept names, or an empty list if no matches are found.
        """
        if relationName is None:
            if conceptName is None:
                return self.relationLinks
            else:
                conceptCN = []

                for r in self.relationLinks:
                    for dn in self.relationLinks[r]:
                        if dn.ontologyNode.name == conceptName:
                            conceptCN.append(dn)

                return conceptCN

        if not isinstance(relationName, str):
            relationName = relationName.name

        if relationName in self.relationLinks:
            relDNs = self.relationLinks[relationName]

            if conceptName is None:
                return relDNs
            else:
                conceptCN = []

            if not isinstance(conceptName, str):
                conceptName = conceptName.name

            for dn in relDNs:
                if dn.ontologyNode.name == conceptName:
                    conceptCN.append(dn)

            return conceptCN
        else:
            return []

    def addRelationLink(self, relationName, dn):
        """Add a relation link between the current DataNode and another DataNode.

        This method establishes a relation link from the current DataNode to another
        DataNode ('dn') under a given relation name. It also updates the impactLinks
        for the target DataNode.

        Args:
            relationName (str): The name of the relation to add.
            dn (DataNode): The target DataNode to link to.

        Returns:
            None
        """
        if relationName is None:
            return

        if relationName not in self.relationLinks:
            self.relationLinks[relationName] = []

        if self._hasLink('_relationIdCache', self.relationLinks, relationName, dn):
            return

        DataNode._invalidateFindCache()

        self.relationLinks[relationName].append(dn)

        # Impact
        if relationName not in dn.impactLinks:
            dn.impactLinks[relationName] = []

        if not dn._hasLink('_impactIdCache', dn.impactLinks, relationName, self):
            dn.impactLinks[relationName].append(self)

    # Results of findDatanodes(select=<Concept or name>) while a
    # ``findDatanodesCache()`` scope is open, else None.  The ILP build asks for
    # the same few concepts dozens of times and each ask walks the whole graph.
    _findCache = None

    @classmethod
    @contextmanager
    def findDatanodesCache(cls):
        """Memoize ``findDatanodes`` for plain concept queries inside the block.

        Only use it around code that does not change the graph's links (the ILP
        solve): any ``addRelationLink`` / ``removeRelationLink`` /
        ``resetChildDataNode`` also clears the cache, but direct edits of
        ``relationLinks`` are not seen.  Nested scopes share the outer cache.
        """
        if cls._findCache is not None:
            yield
            return
        cls._findCache = {}
        try:
            yield
        finally:
            cls._findCache = None

    @classmethod
    def _invalidateFindCache(cls):
        if cls._findCache:
            cls._findCache.clear()

    def _hasLink(self, cacheName, links, relationName, dn):
        """Whether ``dn`` is already in ``links[relationName]`` (by DataNode id).

        Testing ``dn in list`` calls __eq__ on every element, so building a
        node with N links cost O(N^2).  The id set is cached per relation and
        only trusted while it still describes the same list object at the same
        length; any other mutation (replaced list, removal) rebuilds it.
        Appends made here are recorded again after the caller appends.
        """
        current = links[relationName]
        cache = self.__dict__.setdefault(cacheName, {})
        entry = cache.get(relationName)
        if entry is None or entry[0] is not current or entry[1] != len(current):
            entry = (current, len(current), {getattr(d, 'id', None) for d in current})
            cache[relationName] = entry
        ids = entry[2]
        dnId = getattr(dn, 'id', None)
        if dnId in ids:
            return True
        # Caller appends next: keep the entry valid for the longer list.
        ids.add(dnId)
        cache[relationName] = (current, len(current) + 1, ids)
        return False

    def removeRelationLink(self, relationName, dn):
        """Remove a relation link between the current DataNode and another DataNode.

        This method removes a relation link from the current DataNode to another
        DataNode ('dn') under a given relation name. It also updates the impactLinks
        for the target DataNode.

        Args:
            relationName (str): The name of the relation to remove.
            dn (DataNode): The target DataNode to unlink from.

        Returns:
            None
        """
        if relationName is None:
            return

        if relationName not in self.relationLinks:
            return

        DataNode._invalidateFindCache()
        self.relationLinks[relationName].remove(dn)

        # Impact
        if relationName in  dn.impactLinks:
            dn.impactLinks[relationName].remove(self)

    def getLinks(self, relationName = None, conceptName = None):
        """Get links associated with the DataNode based on the relation and concept names.

        This method retrieves the DataNodes linked to the current DataNode through
        either relation links or impact links. You can filter these links based on
        the name of the relation or the name of the concept (ontology node).

        Args:
            relationName (str, optional): The name of the relation to filter by.
                                          Defaults to None.
            conceptName (str, optional): The name of the ontology node (concept) to filter by.
                                         Defaults to None.

        Returns:
            dict or list: A dictionary containing the DataNodes linked through relation or
                          impact links. If relationName or conceptName is provided,
                          returns a list of DataNodes that match the criteria.
        """
        keys = self.relationLinks.keys() | self.impactLinks.keys()

        links = {}
        for k in keys:
            if k not in self.relationLinks:
                links[k] = self.impactLinks[k]
                continue

            if k not in self.impactLinks:
                links[k] = self.relationLinks[k]
                continue

            links[k] = self.impactLinks[k] + self.relationLinks[k]

        if relationName is None:
            if conceptName is None:
                return links
            else:
                conceptCN = []

                for r in links:
                    for dn in links[r]:
                        if dn.ontologyNode.name == conceptName:
                            conceptCN.append(dn)

                return conceptCN

        if not isinstance(relationName, str):
            relationName = relationName.name

        if relationName in links:
            relDNs = links[relationName]

            if conceptName is None:
                return relDNs
            else:
                conceptCN = []

            if not isinstance(conceptName, str):
                conceptName = conceptName.name

            for dn in relDNs:
                if dn.ontologyNode.name == conceptName:
                    conceptCN.append(dn)

            return conceptCN
        else:
            return []

    # --- Contains (children) relation methods

    def getChildDataNodes(self, conceptName = None):
        """Retrieve child DataNodes based on the concept name.

        Args:
            conceptName (str, optional): The name of the concept to filter the child DataNodes.
                                         Defaults to None.

        Returns:
            list: A list of child DataNodes that match the given concept name. Returns None if
                  there are no child DataNodes.
        """
        containsDNs = self.getRelationLinks('contains')

        if conceptName is None:
            return containsDNs

        if containsDNs is None:
            return None

        conceptCN = []

        for dn in containsDNs:
            if isinstance(conceptName, str):
                if dn.ontologyNode.name == conceptName:
                    conceptCN.append(dn)
            else:
                if dn.ontologyNode == conceptName:
                    conceptCN.append(dn)

        return conceptCN

    def addChildDataNode(self, dn):
        """Add a child DataNode to the current DataNode.

        Args:
            dn (DataNode): The DataNode to be added as a child.
        """
        relationName = 'contains'

        # addRelationLink ignores a node that is already linked.
        self.addRelationLink(relationName, dn)

    def removeChildDataNode(self, dn):
        """Remove a child DataNode from the current DataNode.

        Args:
            dn (DataNode): The DataNode to be removed.
        """
        relationName = 'contains'

        self.removeRelationLink(relationName, dn)

    def resetChildDataNode(self):
        """Reset all child DataNodes from the current DataNode.
        """
        relationName = 'contains'

        DataNode._invalidateFindCache()
        self.relationLinks[relationName] = []

    # --- Equality methods

    def getEqualTo(self, equalName="equalTo", conceptName=None):
        """Retrieve DataNodes that are equal to the current DataNode.

        Args:
            equalName (str, optional): The name of the relation for equality. Defaults to "equalTo".
            conceptName (str, optional): The name of the concept to filter the DataNodes.
                                         Defaults to None.

        Returns:
            list: A list of DataNodes that are considered equal to the current DataNode.
        """
        if conceptName:
            dns = self.getRelationLinks(relationName=equalName)

            filteredDns = []
            for dn in dns:
                if dn.getOntologyNode().name == conceptName:
                    filteredDns.append(dn)

            return filteredDns
        else:
            return self.getRelationLinks(relationName=equalName)

    def addEqualTo(self, equalDn, equalName="equalTo"):
        """Add a DataNode that is considered equal to the current DataNode.

        Args:
            equalDn (DataNode): The DataNode to be added.
            equalName (str, optional): The name of the relation for equality. Defaults to "equalTo".
        """
        self.addRelationLink(equalName, equalDn)

    def removeEqualTo(self, equalDn, equalName="equalTo"):
        """Remove a DataNode that is considered equal to the current DataNode.

        Args:
            equalDn (DataNode): The DataNode to be removed.
            equalName (str, optional): The name of the relation for equality. Defaults to "equalTo".
        """
        self.removeRelationLink(equalName, equalDn)


    # --- Query methods

    def findConceptsAndRelations(self, dn, conceptsAndRelations = None, visitedDns = None):
        """Recursively search for concepts and relations in the data graph starting from a given dataNode (dn).

        This method will traverse through linked dataNodes to find concepts and relations. If 'variableSet'
        is present in the attributes, it will return those concepts directly.

        Args:
            dn (DataNode): The dataNode from which to start the search.
            conceptsAndRelations (set, optional): A set to store found concepts and relations. Defaults to None.
            visitedDns (set, optional): A set to keep track of visited dataNodes to prevent cycles. Defaults to None.

        Returns:
            set: A set containing the names of all found concepts and relations.

        """
        if 'variableSet' in self.attributes:
            conceptsAndRelations = set()
            for key in self.attributes['variableSet']:
                if "/label" in key:
                    continue
                conceptsAndRelations.add(key[key.index('<')+1:key.index('>')])

            return conceptsAndRelations
        else:
            if conceptsAndRelations is None:
                conceptsAndRelations = set()
            if visitedDns is None:
                visitedDns = set()

            # Find concepts in dataNode - concept are in attributes from learning sensors
            for att in dn.attributes:
                path_parts = att.split('/')
                if path_parts and path_parts[-1]:
                   att = path_parts[-1]
                
                if att[0] == '<' and att[-1] == '>':
                    if att[1:-1] not in conceptsAndRelations:
                        conceptsAndRelations.add(att[1:-1])
                        _DataNode__Logger.info('Found concept %s in dataNode %s'%(att[1:-1],dn))

            # Recursively find concepts and relations in linked dataNodes
            links = dn.getLinks()
            if links:
                for link in links:
                    for lDn in links[link]:
                        if lDn in visitedDns:
                            continue

                        visitedDns.add(lDn)
                        self.findConceptsAndRelations(lDn, conceptsAndRelations = conceptsAndRelations, visitedDns = visitedDns)

            return conceptsAndRelations

    def findConceptsNamesInDatanodes(self, dns = None, conceptNames = None, relationNames = None):
        """Finds all unique concept and relation names in a list of DataNodes.

        Args:
            dns (list, optional): A list of DataNodes to be searched. Defaults to None.
            conceptNames (set, optional): A set to store the names of concepts found. Defaults to None.
            relationNames (set, optional): A set to store the names of relations found. Defaults to None.

        Returns:
            tuple: A tuple containing two sets: (conceptNames, relationNames).
        """
        if conceptNames is None:
            conceptNames=set()
        if relationNames is None:
            relationNames=set()

        if dns is None:
            dns = [self]

        for dn in dns:
            conceptNames.add(dn.getOntologyNode().name)
            for relName, _ in dn.getRelationLinks().items():
                if relName != 'contains':
                    relationNames.add(relName)

            self.findConceptsNamesInDatanodes(dns=dn.getChildDataNodes(), conceptNames = conceptNames, relationNames = relationNames)

        return conceptNames, relationNames

    def findRootConceptOrRelation(self, relationConcept, usedGraph = None):
        """Finds the root concept or relation of a given relation or concept.

        Args:
            relationConcept (str or Object): The relation or concept to find the root for.
            usedGraph (Object, optional): The ontology graph where the relation or concept exists. Defaults to None.

        Returns:
            Object or str: The root concept or relation.
        """
        if usedGraph is None:
            usedGraph = self.ontologyNode.getOntologyGraph()

        if isinstance(relationConcept, str):
            _relationConcepts = self.findConcept(relationConcept)

            if _relationConcepts:
                relationConcept = _relationConcepts[0]
            else:
                return relationConcept

        # Does this concept or relation has parent (through _isA)

        if isinstance(relationConcept, tuple):
            relationConcept = relationConcept[0]

        try:
            isAs = relationConcept.is_a()
        except (AttributeError, TypeError):
            isAs = []

        for _isA in isAs:
            _relationConcept = _isA.dst

            return  self.findRootConceptOrRelation(_relationConcept, usedGraph)

        # If the provided concept or relation is root (has not parents)
        return relationConcept

    def __testDataNode(self, dn, test):
        """Tests a DataNode based on various types of conditions.

        Args:
            dn (Object): The DataNode to be tested.
            test (tuple/list/str/int): The conditions to test the DataNode.

        Returns:
            bool: True if the DataNode satisfies the conditions, False otherwise.
        """
        if test is None:
            return False

        if isinstance(test, tuple) or isinstance(test, list): # tuple with at least three elements (concept, key elements, value of attribute)
            _test = []
            for t in test:
                if isinstance(t, tuple):
                    r = self.__testDataNode(dn, t)

                    if not r:
                        return False
                else:
                    _test.append(t)

            if len(_test) == 0:
                return True
            else:
                test = _test

            if len(test) >= 3:
                if isinstance(test[0], str):
                    if dn.getOntologyNode().name != test[0]:
                        return False
                else:
                    if dn.getOntologyNode().name != test[0].name:
                        return False

                keys = test[1:-1]
                v = dn.getAttribute(*keys)

                last = test[-1]
                if v == last:
                    return True
                else:
                    return False
        else:
            test = [test]

        for i, t in enumerate(test):
            if isinstance(t, int):
                if dn.getInstanceID() == t:
                    return True
                else:
                    return False

            if t == "instanceID" and i < len(test) - 1:
                if dn.getInstanceID() == test[i+1]:
                    return True
                else:
                    return False

            if not isinstance(t, str):
                t = t.name

            if t == dn.getOntologyNode().name:
                return True
            else:
                return False

    def getDnsForRelation(self, rel):
        """Get DataNodes associated with a given relation.

        The method first finds the root concept or relation for the given 'rel'.
        Depending on what it finds, it returns the corresponding DataNodes.

        Args:
            rel (str/Object): The relation or concept for which DataNodes are needed.

        Returns:
            list: A list of DataNodes corresponding to the relation, or [None] if not found.
        """
        
        relRoot = self.findRootConceptOrRelation(rel)

        if relRoot is None:
            return [None]

        if isinstance(relRoot, Contains):

            relRoot = "contains" #TODO fix the generic name for multiple constaints

        if not isinstance(relRoot, str):
            relRoot = relRoot.name  

        if relRoot.endswith(".reversed"):
            relRoot = relRoot[:-len(".reversed")]
            if relRoot in self.impactLinks:
                return self.impactLinks[relRoot]
            else:
                return [None]
        elif relRoot in self.relationLinks:
            return self.relationLinks[relRoot]
        else:
            return [None]

    def findDatanodes(self, dns = None, select = None, indexes = None, visitedDns = None, depth = 0):
        """Find and return DataNodes based on the given query conditions.

        Inside a ``findDatanodesCache()`` scope a top-level query by a plain
        concept (or concept name) is answered from a cache; the caller always
        gets its own list.  See ``_findDatanodes`` for the arguments.
        """
        cache = DataNode._findCache
        if (cache is not None and not depth and dns is None and indexes is None
                and isinstance(select, (Concept, str))):
            key = (id(self), select if isinstance(select, str) else id(select))
            found = cache.get(key)
            if found is None:
                found = cache[key] = self._findDatanodes(dns, select, indexes, visitedDns, depth)
            return list(found)
        return self._findDatanodes(dns, select, indexes, visitedDns, depth)

    def _findDatanodes(self, dns = None, select = None, indexes = None, visitedDns = None, depth = 0):
        """Find and return DataNodes based on the given query conditions.

        Args:
            dns (list): List of DataNodes to start with.
            select (object): Query condition for selecting DataNodes.
            indexes (dict): Optional query filtering.
            visitedDns (OrderedSet): Keeps track of already visited DataNodes.
            depth (int): Depth of the recursive call.

        Returns:
            list: List of DataNodes that satisfy the query condition.
        """
        # If no DataNodes provided use self
        if not depth and dns is None:
            dns = [self]

        returnDns = []
        # DataNode equality is by id, so track membership in a set: testing
        # ``dn in returnDns`` walked the list calling __eq__ (quadratic).
        returnIds = set()

        # If empty list of provided DataNodes then return - it is a recursive call with empty list
        if dns is None or len(dns) == 0:
            return returnDns

        # No select provided - query not defined - return
        if select is None:
            if depth == 0 and not returnDns:
                _DataNode__Logger.warning('Not found any DataNode - no value for the select part of query provided')

            return returnDns

        # Check each provided DataNode if it satisfy the select part of the query
        for dn in dns:
            # Test current DataNote against the query
            if self.__testDataNode(dn, select):
                if dn.id not in returnIds:
                    returnIds.add(dn.id)
                    returnDns.append(dn)

            if not visitedDns:
                visitedDns = OrderedSet()

            visitedDns.add(dn)

        # Call recursively
        newDepth = depth + 1
        for dn in dns:
            # Visit  DataNodes in links
            for r, rValue in dn.getLinks().items():

                # Check if the nodes already visited
                dnsToVisit = OrderedSet()
                for rDn in rValue:
                    if rDn not in visitedDns:
                        dnsToVisit.add(rDn)

                if not dnsToVisit:
                    continue

                # Visit DataNodes in the current relation
                currentRelationDns = self.findDatanodes(dnsToVisit, select = select, indexes = indexes, visitedDns = visitedDns, depth = newDepth)

                if currentRelationDns is not None:
                    for currentRDn in currentRelationDns:
                        if currentRDn.id not in returnIds:
                            returnIds.add(currentRDn.id)
                            returnDns.append(currentRDn)

        if depth: # Finish recursion
            return returnDns

        # If index provided in query then filter the found results for the select part of query through the index part of query
        if (indexes != None):
            currentReturnDns = [] # Will contain results from returnDns satisfying the index
            currentReturnIds = set()

            for dn in returnDns:
                fit = True
                for indexName, indexValue in indexes.items():

                    relDns = dn.getDnsForRelation(indexName)

                    if relDns is None or len(relDns) == 0 or relDns[0] is None:
                        fit = False
                        break

                    found = False
                    for rDn in relDns:
                        if isinstance(indexValue, tuple):
                            _test = []
                            for t in indexValue:
                                if isinstance(t, tuple):
                                    r = self.__testDataNode(rDn, t)

                                    if r:
                                        found = True
                                        break
                                else:
                                    _test.append(t)

                            if len(_test) == 0:
                                continue
                            else:
                                indexValue = _test

                        if self.__testDataNode(rDn, indexValue):
                            found = True
                            break

                    if not found:
                        fit = False
                        break

                if fit:
                    if dn.id not in currentReturnIds:
                        currentReturnIds.add(dn.id)
                        currentReturnDns.append(dn)

            returnDns = currentReturnDns

        # If not fund any results
        if depth == 0 and not returnDns:
            _DataNode__Logger.debug('Not found any DataNode for - %s -'%(select))

        # Sort results according to their ids
        if returnDns:
            returnDnsNotSorted = OrderedDict()
            for dn in returnDns:
                returnDnsNotSorted[dn.getInstanceID()] = dn

            returnDnsSorted = OrderedDict(sorted(returnDnsNotSorted.items()))

            returnDns = [*returnDnsSorted.values()]

        return returnDns

    # Get root of the dataNode
    def getRootDataNode(self):
        """Get the root DataNode.

        Returns:
            object: The root DataNode.
        """
        if "contains" in self.impactLinks:
            return self.impactLinks["contains"][0].getRootDataNode()
        else:
            return self

    def _searchConceptsInGraph(self, conceptName, graph, conceptsMap):
        """Helper method to search for concepts in a given graph.
        
        Args:
            conceptName (str): The name of the concept to find.
            graph (object): The graph to search in.
            conceptsMap (dict): The concepts map to store results.
            
        Returns:
            tuple or None: Found concept details or None.
        """
        for conceptNameItem in graph.concepts:
            if conceptName == conceptNameItem:
                concept = graph.concepts[conceptNameItem]
                conceptsMap[conceptName] = (concept, concept.name, None, 1)
                return conceptsMap[conceptName]

            elif isinstance(graph.concepts[conceptNameItem], EnumConcept):
                vlen = len(graph.concepts[conceptNameItem].enum)

                if conceptName in graph.concepts[conceptNameItem].enum:
                    concept = graph.concepts[conceptNameItem]
                    conceptsMap[conceptName] = (concept, conceptName, graph.concepts[conceptNameItem].get_index(conceptName), vlen)
                    return conceptsMap[conceptName]
        
        return None

    def findConcept(self, conceptName, usedGraph = None):
        """Find concept based on the name in the ontology graph.

        Args:
            conceptName (str or Concept): The name of the concept to find.
            usedGraph (object): The ontology graph to search within if not provided, defaults to the ontology graph associated with self master graph

        Returns:
            tuple or None: A tuple containing details about the found concept or None if not found.
        """
        if '<' in conceptName:
            conceptName = conceptName[1:-1]

        if not usedGraph:
            usedGraph = self.ontologyNode.getOntologyGraph()
            if usedGraph.sup:
                usedGraph = usedGraph.sup

        if isinstance(conceptName, Concept):
            conceptName = conceptName.name()

        # Initialize concepts map for usedGraph if not exists
        if usedGraph not in self.conceptsMap:
            self.conceptsMap[usedGraph] = {}

        usedGraphConceptsMap = self.conceptsMap[usedGraph]

        # Check cache first
        if conceptName in usedGraphConceptsMap:
            return usedGraphConceptsMap[conceptName]

        # Search in main graph
        result = self._searchConceptsInGraph(conceptName, usedGraph, usedGraphConceptsMap)
        if result:
            return result

        # Search in subgraphs
        subGraph_keys = [key for key in usedGraph.subgraphs]
        for subGraphKey in subGraph_keys:
            subGraph = usedGraph.subgraphs[subGraphKey]
            result = self._searchConceptsInGraph(conceptName, subGraph, usedGraphConceptsMap)
            if result:
                return result

        # Not found
        usedGraphConceptsMap[conceptName] = None
        return None

    def isRelation(self, conceptRelation, usedGraph = None):
        """Check if a concept is a relation.

        Args:
            conceptRelation (str or Concept): The concept or relation to check.
            usedGraph (object, optional): The ontology graph to use. Defaults to the one associated with self.

        Returns:
            bool: True if the concept is a relation, otherwise False.
        """
        if usedGraph is None:
            usedGraph = self.ontologyNode.getOntologyGraph()

        if isinstance(conceptRelation, str):
            conceptRelation = self.findConcept(conceptRelation)

            if conceptRelation == None:
                return False

            conceptRelation = conceptRelation[0]

        from  domiknows.graph.relation import Relation
        if isinstance(conceptRelation, Relation):
            return True

        if len(conceptRelation.has_a()) > 0:
            return True

        for _isA in conceptRelation.is_a():
            _conceptRelation = _isA.dst

            if self.__isRelation(_conceptRelation, usedGraph):
                return True

        return False

    def getRelationAttrNames(self, conceptRelation, usedGraph = None):
        """Get attribute names for a given relation or concept that is a relation.

        Args:
            conceptRelation (Concept): The concept or relation to check for attributes.
            usedGraph (object, optional): The ontology graph to use. Defaults to the ontology graph associated with self.

        Returns:
            OrderedDict or None: An ordered dictionary of attribute names and their corresponding concepts, or None if no attributes found.
        """
        if usedGraph is None:
            usedGraph = self.ontologyNode.getOntologyGraph()

        if len(conceptRelation.has_a()) > 0:
            relationAttrs = OrderedDict()
            for _, rel in enumerate(conceptRelation.has_a()):
                dstName = rel.dst.name
                relationAttr = self.findConcept(dstName, usedGraph)[0]

                relationAttrs[rel.name] = relationAttr

            return relationAttrs

        for _isA in conceptRelation.is_a():
            _conceptRelation = _isA.dst

            resultForCurrent = self.__getRelationAttrNames(_conceptRelation, usedGraph)

            if bool(resultForCurrent):
                return resultForCurrent

        return None

    # ----------------- Active Executable LC methods

    def _getExecutableConstraintDataNode(self):
        """Return this sample's constraint DataNode, if one exists.

        Constraint DataNodes are normally direct children of the sample root.
        The builder lookup is retained as a fallback for older construction
        paths where the constraint node is registered but not linked through
        ``contains``.

        Raises:
            ValueError: If the selected lookup path finds multiple constraint
                DataNodes for this sample.
        """
        constraint_concept = self.graph.get_constraint_concept()
        constraint_name = constraint_concept.name

        direct_matches = self.getChildDataNodes(
            conceptName=constraint_concept
        ) or []
        if len(direct_matches) > 1:
            raise ValueError(
                f'Multiple constraint datanodes (for concept {constraint_name}) '
                f'found: {len(direct_matches)}, expected one.'
            )
        if direct_matches:
            return direct_matches[0]

        if not self.myBuilder:
            return None

        builder_matches = self.myBuilder.findDataNodesInBuilder(
            select=constraint_name
        )
        if len(builder_matches) > 1:
            raise ValueError(
                f'Multiple constraint datanodes (for concept {constraint_name}) '
                f'found: {len(builder_matches)}, expected one.'
            )
        if not builder_matches:
            return None

        return builder_matches[0]

    def _clearExecutableConstraintAnswers(self):
        """Remove persisted answers/confidences for executable constraints.

        Returns:
            bool: ``True`` when a constraint DataNode was found, otherwise
                ``False``.
        """
        constraint_dn = self._getExecutableConstraintDataNode()
        if constraint_dn is None:
            return False

        for lc_name in self.graph.executableLCs:
            constraint_dn.attributes.pop(f'{lc_name}/answer', None)
            constraint_dn.attributes.pop(f'{lc_name}/probability', None)

        return True

    def _writeExecutableConstraintAnswers(self, answers):
        """Write winning native hypothesis values to the constraint DataNode.

        Args:
            answers: Mapping from executable constraint name to its selected
                hypothesis value.

        Returns:
            bool: ``True`` when the answers were written, otherwise ``False``.
        """
        constraint_dn = self._getExecutableConstraintDataNode()
        if constraint_dn is None:
            return False

        for lc_name, answer in answers.items():
            constraint_dn.attributes[f'{lc_name}/answer'] = answer

        return True

    def _writeExecutableConstraintResults(self, results):
        """Persist decoded non-ILP answers and their selected probabilities."""
        constraint_dn = self._getExecutableConstraintDataNode()
        if constraint_dn is None:
            return False

        for lc_name, result in results.items():
            constraint_dn.attributes[f'{lc_name}/answer'] = result['answer']
            constraint_dn.attributes[f'{lc_name}/probability'] = float(
                result['probability']
            )

        return True
    
    def getExecutableConstraintLabels(self):
        """Get all active executable constraint labels from the constraint datanode.
        
        Finds the constraint concept's DataNode and returns its attributes dict
        (format: {'LC{n}/label': label_value, ...}).
        
        Returns:
            dict: Executable constraint labels dict, or empty dict if no constraint datanode found.
            
        Raises:
            ValueError: If multiple constraint datanodes are found.
        """
        constraint_dn = self._getExecutableConstraintDataNode()
        if constraint_dn is None:
            return {}

        return constraint_dn.getAttributes()

    def getExecutableConstraintLabel(self, lcName):
        """Get the label for a specific active executable constraint.
        
        Args:
            lcName (str): Name of the executable constraint (e.g. 'LC0').
            
        Returns:
            torch.Tensor or None: The label tensor if found, None otherwise.
        """
        labels = self.getExecutableConstraintLabels()
        key = f'{lcName}/label'
        label = labels.get(key, None)
        if label is not None:
            if label.dim() == 0:
                label = label.unsqueeze(0)
            label = label.squeeze()
            
        return label
    
    def getActiveExecutableConstraintNames(self):
        """Get the set of active executable constraint names from constraint labels.
        
        Parses the constraint labels dict keys (format 'LC{n}/label') to extract
        the executable constraint names (e.g. 'LC0', 'LC1').
        
        Returns:
            set: Set of active executable constraint name strings.
        """
        read_labels = self.getExecutableConstraintLabels()
        names = {
            key[:-len('/label')]
            for key in read_labels
            if isinstance(key, str) and key.endswith('/label')
        }
        # The constraint concept's own label sensor (e.g. ``constraint['label']``)
        # is stored as ``label/label`` on the same DataNode. Keep only names
        # that correspond to compiled executable constraints so that phantom
        # entries never reach the ILP/answer solver.
        executable = getattr(self.graph, 'executableLCs', None)
        if executable is not None:
            names = {name for name in names if name in executable}
        return names

    def getExecutableConstraintBindings(self, lcName):
        """Return ordered concept-slot bindings for an executable template.

        Bindings are control metadata carried by ``LogicDataset`` in the
        original builder item; they are intentionally not tensorized into a
        DataNode attribute. Non-parameterized datasets return an empty tuple.
        """
        from .executable import LogicDataset

        builder = self.myBuilder
        if builder is None:
            return ()
        data_item = builder.get('data_item', {})
        binding_map = data_item.get(LogicDataset.BINDINGS_KEY, {})
        return tuple(binding_map.get(lcName, ()))

    def hasParameterizedExecutableBindings(self):
        """Whether the current builder item contains template bindings."""
        from .executable import LogicDataset

        builder = self.myBuilder
        if builder is None:
            return False
        return bool(
            builder.get('data_item', {}).get(LogicDataset.BINDINGS_KEY))
    
    def setActiveExecutableLCs(self):
        read_labels = self.getExecutableConstraintLabels()
        if not read_labels:
            return

        active_lc_names = self.getActiveExecutableConstraintNames()

        no_active_lcs = len(active_lc_names)
        _DataNode__Logger.info('Number of active executive LCs: %d' % (no_active_lcs))

        # Update only constraints whose state changed. The first call performs
        # one full initialization; subsequent scene-grouped items touch at most
        # the previous and current scene's small executable sets instead of
        # rescanning every executable constraint in the union graph.
        previous = getattr(self.graph, '_active_executable_lc_names', None)
        if previous is None:
            for lc_name, lc in self.graph.executableLCs.items():
                is_active = lc_name in active_lc_names
                lc.active = is_active
                lc.innerLC.active = is_active
        else:
            for lc_name in previous - active_lc_names:
                lc = self.graph.executableLCs.get(lc_name)
                if lc is not None:
                    lc.active = False
                    lc.innerLC.active = False
            for lc_name in active_lc_names - previous:
                lc = self.graph.executableLCs.get(lc_name)
                if lc is not None:
                    lc.active = True
                    lc.innerLC.active = True
        self.graph._active_executable_lc_names = frozenset(active_lc_names)

        return read_labels
                
    #----------------- Solver methods

    # cache
    collectedConceptsAndRelations = None

    def collectConceptsAndRelations(self, conceptsAndRelations = None):
        """Collect all the concepts and relations from the data graph and transform them into tuple form.

        Args:
            conceptsAndRelations (set, optional): A set to store the found concepts and relations. Defaults to None.

        Returns:
            list: A list of tuples, each representing a concept or relation with additional information.
        """
        if conceptsAndRelations is None:
            conceptsAndRelations = set()

        if self.collectedConceptsAndRelations:
            return self.collectedConceptsAndRelations

        # Search the graph starting from self for concepts and relations
        candR = self.findConceptsAndRelations(self)
        self.rootConcepts = []

        returnCandR = []

        # Process founded concepts - translate them to tuple form with more information needed for logical constraints and metrics
        for c in candR:
            if not self.findConcept(c):
                continue
            
            _concept = self.findConcept(c)[0]

            if _concept is None:
                continue

            if isinstance(_concept, tuple):
                _concept = _concept[0]

            # Check if this is multiclass concept
            if isinstance(_concept, EnumConcept):
                self.rootConcepts.append((_concept, len(_concept.enum)))

                for i, a in enumerate(_concept.enum):

                    if conceptsAndRelations and a not in conceptsAndRelations:
                        # continue
                        pass

                    returnCandR.append((_concept, a, i, len(_concept.enum))) # Create tuple representation for multiclass concept
            else:
                self.rootConcepts.append((_concept, 1))

                if conceptsAndRelations and c not in conceptsAndRelations and _concept not in conceptsAndRelations:
                    continue

                returnCandR.append((_concept, _concept.name, None, 1)) # Create tuple representation for binary concept

        self.collectedConceptsAndRelations = returnCandR
        return self.collectedConceptsAndRelations

    def getILPSolver(self, conceptsRelations = None):
        """Get the ILP Solver instance based on the given concepts and relations.

        Args:
            conceptsRelations (list, optional): A list of concepts and relations to be considered. Defaults to None.

        Returns:
            tuple: An instance of ILP Solver and the list of processed concepts and relations.

        Raises:
            DataNodeError: If the ILP Solver is not initialized.
        """
        if conceptsRelations is None:
            conceptsRelations = []

        _conceptsRelations = []

        # Get ontology graphs and then ilpOntsolver
        myOntologyGraphs = {self.ontologyNode.getOntologyGraph()}

        for currentConceptOrRelation in conceptsRelations:
            if isinstance(currentConceptOrRelation, str):
                currentConceptOrRelation = self.findConcept(currentConceptOrRelation)

            _conceptsRelations.append(currentConceptOrRelation)

            if isinstance(currentConceptOrRelation, tuple):
                currentOntologyGraph = currentConceptOrRelation[0].getOntologyGraph()
            else:
                currentOntologyGraph = currentConceptOrRelation.getOntologyGraph()

            if currentOntologyGraph is not None:
                myOntologyGraphs.add(currentOntologyGraph)

        myilpOntSolver = ilpOntSolverFactory.getOntSolverInstance(myOntologyGraphs)

        if not myilpOntSolver:
            _DataNode__Logger.error("ILPSolver not initialized")
            raise DataNode.DataNodeError("ILPSolver not initialized")

        return myilpOntSolver, _conceptsRelations

    def collectInferredResults(self, concept, inferKey):
        """Collect inferred results based on the given concept and inference key.

        Args:
            concept (Concept or tuple): The concept for which to collect inferred results.
            inferKey (str): The type of inference, e.g., 'ILP', 'softmax', 'argmax'.

        Returns:
            torch.Tensor: Tensor containing collected attribute list.
        """
        collectAttributeList = []

        if not isinstance(concept, tuple):
            if not isinstance(concept, Concept):
                concept = self.findConcept(concept)
                if concept is None:
                    return torch.tensor(collectAttributeList)

            if isinstance(concept, EnumConcept):
                concept = (concept, concept.name, None, len(concept.enum))
            else:
                concept = (concept, concept.name, None, 1)

        rootConcept = self.findRootConceptOrRelation(concept[0])

        # ``is None``: a leaf Concept (no contained concepts) is falsy through
        # ``__len__`` and must not be mistaken for a missing root.
        if rootConcept is None:
            return torch.tensor(collectAttributeList)

        rootConceptDns = self.findDatanodes(select = rootConcept)

        if not rootConceptDns:
            return torch.tensor(collectAttributeList)

        if getDnSkeletonMode() and "variableSet" in self.attributes:
            vKeyInVariableSet = rootConcept.name + "/<" + concept[0].name +">"

            # inferKey
            inferKeyInVariableSet = vKeyInVariableSet + "/" + inferKey

            if self.hasAttribute(inferKeyInVariableSet):
                return self.getAttribute(inferKeyInVariableSet)

        keys = [concept, inferKey]

        for dn in rootConceptDns:
            rTensor = dn.getAttribute(*keys)
            if rTensor is None:
                continue

            if torch.is_tensor(rTensor):
                if len(rTensor.shape) == 0 or len(rTensor.shape) == 1 and rTensor.shape[0] == 1:
                    collectAttributeList.append(rTensor.item())
                elif (concept[2] is None) and concept[3] == 1: # local/argmax, rTensor.shape[0] == 2
                    collectAttributeList.append(rTensor[1])
                elif concept[2] is not None: # multiclass given index(concept[2]) of the multiclass category
                    collectAttributeList.append(rTensor[concept[2]])
                elif (concept[2] is None) and concept[3] > 1: # multiclass as whole thus no index
                    collectAttributeList.append(rTensor)
            elif isinstance(rTensor, (list,tuple)) and len(rTensor) == 1:
                collectAttributeList.append(rTensor[0])
            elif rTensor:
                collectAttributeList.append(1)
            else:
                collectAttributeList.append(0)

        if collectAttributeList and torch.is_tensor(collectAttributeList[0]):
            return torch.stack(tuple(collectAttributeList), dim=0)

        return torch.as_tensor(collectAttributeList)

    def infer(self):
        """Calculate argMax and softMax for the ontology-based data structure.
        
        This method calculates argmax/softmax ACROSS all datanodes (GLOBAL perspective):
        - Collects values from ALL datanodes for a concept into a single tensor
        - Finds which datanode has the maximum value (argmax gives index of winning datanode)
        - Softmax is computed over all datanodes, showing probability distribution across them
        - Example: If we have 3 datanodes with values [0.2, 0.8, 0.5], argmax=1 (2nd datanode wins)
        
        Compare with inferLocal() which calculates argmax/softmax WITHIN each datanode independently.
        """
        conceptsRelations = self.collectConceptsAndRelations()

        for c in conceptsRelations:
            cRoot = self.findRootConceptOrRelation(c[0])

            # ----- skeleton - tensor
            if getDnSkeletonMode() and "variableSet" in self.attributes:
                vKeyInVariableSet = cRoot.name + "/<" + c[0].name +">"

                # softmax
                softmaxKeyInVariableSet = vKeyInVariableSet + "/softmax"

                if not self.hasAttribute(softmaxKeyInVariableSet):
                    vKeyInVariableSetValues = self.attributes["variableSet"][vKeyInVariableSet]
                    if c[2] is not None:
                        v = vKeyInVariableSetValues[:, c[2]]
                    else:
                        v = vKeyInVariableSetValues[:, 1]

                    # check if v is None or not a tensor
                    if v is None or not torch.is_tensor(v):
                        continue

                    if not(isinstance(v, torch.FloatTensor) or isinstance(v, torch.cuda.FloatTensor)):
                        v = v.float()

                    vSoftmaxT = torch.nn.functional.softmax(v, dim=-1)
                    self.attributes["variableSet"][softmaxKeyInVariableSet] = vSoftmaxT

                # argmax
                argmaxKeyInVariableSet = vKeyInVariableSet + "/argmax"
                if not self.hasAttribute(argmaxKeyInVariableSet):
                    vKeyInVariableSetValues = self.attributes["variableSet"][vKeyInVariableSet]
                    if c[2] is not None:
                        v = vKeyInVariableSetValues[:, c[2]]
                    else:
                        v = vKeyInVariableSetValues[:, 1]

                    vArgmaxTInxexes = torch.argmax(v, dim=-1)
                    vArgmax = torch.zeros_like(v).scatter_(-1, vArgmaxTInxexes.unsqueeze(-1), 1.)

                    self.attributes["variableSet"][argmaxKeyInVariableSet] = vArgmax

                # This is test
                if False:
                    dns = self.findDatanodes(select = cRoot)
                    for dn in dns:
                        keyArgmax = "<" + c[0].name + ">/argmax"
                        keySoftMax = "<" + c[0].name + ">/softmax"

                        index = c[2]
                        if index is None:
                            index = 1

                        s = dn.getAttribute(keySoftMax)[c[2]]
                        a = dn.getAttribute(keyArgmax)[c[2]]
                        continue

            else:
                # ---- loop through dns (GLOBAL CALCULATION MODE)
                # This mode collects values from ALL datanodes and compares them
                # to find which datanode has the maximum value (global competition)
                dns = self.findDatanodes(select = cRoot)

                if not dns:
                    continue

                vs = []  # Collect one value from each datanode

                for dn in dns:
                    v = dn.getAttribute(c[0])

                    if v is None:
                        vs = []
                        break
                    elif not torch.is_tensor(v):
                        vs = []
                        break
                    else:
                        if c[2] is not None:
                            vs.append(v[c[2]])
                        else:
                            if len(v.size()) != 1 or v.size()[0] != 2:
                                vs = []
                                break
                            else:
                                vs.append(v[1])

                if not vs:
                    continue

                # Create tensor with one value per datanode: t[i] = value from dns[i]
                t = torch.tensor(vs)
                t[torch.isnan(t)] = 0 # NAN  -> 0

                # Find which datanode (by position index) has the maximum value
                vM = torch.argmax(t).item() # argmax: index of winning datanode

                # Elements for softmax (computed across all datanodes)
                tExp = torch.exp(t)
                tExpSum = torch.sum(tExp).item()

                keyArgmax = "<" + c[0].name + ">/argmax"
                keySoftMax = "<" + c[0].name + ">/softmax"

                # Add argmax and softmax to DataNodes
                # Using enumerate to get position index (idx) which matches the tensor position
                # idx=0 corresponds to first datanode, idx=1 to second, etc.
                for idx, dn in enumerate(dns):
                    if keyArgmax not in dn.attributes:
                        dn.attributes[keyArgmax] = torch.empty(c[3], dtype=torch.float)

                    # Set argmax=1 only for the winning datanode (at position vM)
                    if idx == vM:
                        dn.attributes[keyArgmax][c[2]] = 1
                    else:
                        dn.attributes[keyArgmax][c[2]] = 0

                    if keySoftMax not in dn.attributes:
                        dn.attributes[keySoftMax] = torch.empty(c[3], dtype=torch.float)

                    # Softmax probability for this datanode relative to all datanodes
                    dnSoftmax = tExp[idx]/tExpSum
                    dn.attributes[keySoftMax][c[2]] = dnSoftmax.item()

    def inferGumbelLocal(self, temperature=1.0, hard=False):
        """
        Apply Gumbel-Softmax to local inference results for differentiable discrete sampling.
        
        This method modifies the local/softmax attributes in-place to use Gumbel-Softmax
        instead of standard softmax, enabling better gradient flow for discrete decisions.
        
        Args:
            temperature (float): Controls sharpness of distribution (lower = more discrete)
            hard (bool): If True, use straight-through estimator (discrete forward, soft backward)
        """
        from torch.nn import functional as F
        
        conceptsRelations = self.collectConceptsAndRelations()
        
        for c in conceptsRelations:
            cRoot = self.findRootConceptOrRelation(c[0])
            
            # Handle skeleton mode with tensor
            if getDnSkeletonMode() and "variableSet" in self.attributes:
                vKeyInVariableSet = cRoot.name + "/<" + c[0].name +">"
                localSoftmaxKeyInVariableSet = vKeyInVariableSet + "/local/softmax"
                
                if self.hasAttribute(localSoftmaxKeyInVariableSet):
                    # Already computed, apply Gumbel-Softmax
                    logits = self.attributes["variableSet"][vKeyInVariableSet]
                    
                    if logits is None or not torch.is_tensor(logits):
                        continue
                    
                    if not(isinstance(logits, torch.FloatTensor) or isinstance(logits, torch.cuda.FloatTensor)):
                        logits = logits.float()
                    
                    # Apply Gumbel-Softmax
                    gumbels = -torch.empty_like(logits).exponential_().log()
                    gumbels = (logits + gumbels) / temperature
                    y_soft = F.softmax(gumbels, dim=-1)
                    
                    if hard:
                        # Straight-through estimator
                        if y_soft.dim() > 1:
                            index = y_soft.max(dim=1, keepdim=True)[1]
                            y_hard = torch.zeros_like(logits).scatter_(1, index, 1.0)
                        else:
                            index = y_soft.max(dim=-1, keepdim=True)[1]
                            y_hard = torch.zeros_like(logits).scatter_(-1, index, 1.0)
                        y_soft = y_hard - y_soft.detach() + y_soft
                    
                    self.attributes["variableSet"][localSoftmaxKeyInVariableSet] = y_soft
            else:
                # Handle individual DataNodes
                dns = self.findDatanodes(select=cRoot)
                if not dns:
                    continue
                
                keySoftmax = "<" + c[0].name + ">/local/softmax"
                
                for dn in dns:
                    if dn.hasAttribute(keySoftmax):
                        # Get the logits (pre-softmax values)
                        logits = dn.getAttribute(c[0])
                        
                        if logits is None or not torch.is_tensor(logits):
                            continue
                        
                        if not(isinstance(logits, torch.FloatTensor) or isinstance(logits, torch.cuda.FloatTensor)):
                            logits = logits.float()
                        
                        # Apply Gumbel-Softmax
                        gumbels = -torch.empty_like(logits).exponential_().log()
                        gumbels = (logits + gumbels) / temperature
                        y_soft = F.softmax(gumbels, dim=-1)
                        
                        if hard:
                            # Straight-through estimator
                            index = y_soft.max(dim=-1, keepdim=True)[1]
                            y_hard = torch.zeros_like(logits).scatter_(-1, index, 1.0)
                            y_soft = y_hard - y_soft.detach() + y_soft
                        
                        # Update the softmax attribute with Gumbel-Softmax result
                        dn.attributes[keySoftmax] = y_soft.squeeze(0) if y_soft.dim() > 1 and y_soft.shape[0] == 1 else y_soft
    
    def inferLocal(self, keys=("softmax", "argmax"), Acc=None):
        """
        Infer local probabilities and information for given concepts and relations.
        
        This method calculates argmax/softmax WITHIN each datanode independently (LOCAL perspective):
        - Each datanode's values are processed separately without comparing across datanodes
        - For each datanode, finds which class/feature has the maximum value within that datanode
        - Softmax is computed over the values within each datanode independently
        - Example: DataNode1 [0.2, 0.8] → argmax at index 1; DataNode2 [0.9, 0.1] → argmax at index 0
        
        Compare with infer() which calculates argmax/softmax ACROSS all datanodes (global competition).

        Args:
            keys (tuple): Tuple containing the types of information to infer ('softmax', 'argmax', etc.).
            Acc (dict, optional): Accuracy dictionary mapping concept names to accuracy values (0.0-1.0).
                                  Used to weight normalized probabilities based on concept-specific accuracy.
                                  Higher accuracy concepts get stronger multipliers (raised to power 4 or 8).
                                  Example: Acc={'SentimentConcept': 0.95, 'EntityConcept': 0.87}

        Attributes affected:
            - This function manipulates the 'attributes' dictionary attribute of the class instance.
        """
        startInferLocal = perf_counter()

        # Go through keys and remove anything from each of them which is before slash, including slash
        keys = [key[key.rfind('/')+1:] for key in keys]

        conceptsRelations = self.collectConceptsAndRelations()

        # normalized_keys: Advanced probability normalization methods that adjust softmax probabilities
        # These methods apply transformations beyond basic softmax, incorporating entropy, mean deviation, etc.
        # - normalizedProb: Softmax weighted by inverse entropy and mean normalization
        # - meanNormalizedProb: Simple mean normalization without entropy
        # - normalizedProbAll: Entropy normalization with powered deviation adjustment
        # - meanNormalizedProbStd: Standard deviation-based adjustment
        # - normalizedProbAcc: Entropy normalization weighted by concept accuracy (uses Acc param)
        # - entropyNormalizedProbAcc: Pure entropy normalization weighted by accuracy (uses Acc param)
        # - normalizedJustAcc: Softmax weighted only by accuracy multiplier (uses Acc param)
        normalized_keys = set([
                    "normalizedProb", "meanNormalizedProb",
                    "normalizedProbAll", "meanNormalizedProbStd",
                    "normalizedProbAcc", "entropyNormalizedProbAcc",
                    "normalizedJustAcc",
                    ])

        # Check if we need to compute softmax first (required for normalized methods)
        if "softmax" in keys or normalized_keys.intersection(set(keys)):
            needSoftmax = True
        else:
            needSoftmax = False

        for c in conceptsRelations:
            cRoot = self.findRootConceptOrRelation(c[0])
            inferLocalKeys = list(keys) # used to check if all keys are calculated

            # ----- skeleton - tensor
            if getDnSkeletonMode() and "variableSet" in self.attributes:

                vKeyInVariableSet = cRoot.name + "/<" + c[0].name +">"

                if needSoftmax:
                    localSoftmaxKeyInVariableSet = vKeyInVariableSet + "/local/softmax"

                    if "softmax" in inferLocalKeys:
                        inferLocalKeys.remove("softmax")

                    if not self.hasAttribute(localSoftmaxKeyInVariableSet):
                        v = self.attributes["variableSet"][vKeyInVariableSet]

                        # check if v is None or not a tensor
                        if v is None or not torch.is_tensor(v):
                            continue

                        if not(isinstance(v, torch.FloatTensor) or isinstance(v, torch.cuda.FloatTensor)):
                            v = v.float()

                        vSoftmaxT = torch.nn.functional.softmax(v, dim=-1)
                        self.attributes["variableSet"][localSoftmaxKeyInVariableSet] = vSoftmaxT

                if "argmax" in keys:
                    localArgmaxKeyInVariableSet = vKeyInVariableSet + "/local/argmax"
                    inferLocalKeys.remove("argmax")

                    if not self.hasAttribute(localArgmaxKeyInVariableSet):
                        v = self.attributes["variableSet"][vKeyInVariableSet]

                        # Check if tensor is valid
                        if v is None or not torch.is_tensor(v):
                            continue

                        # Handle different tensor dimensions
                        if v.dim() > 1:
                            vArgmaxIndexes = torch.argmax(v, dim=1)
                            vArgmax = torch.zeros_like(v).scatter_(1, vArgmaxIndexes.unsqueeze(1), 1.)
                        else:
                            vArgmaxIndex = torch.argmax(v).item()
                            vArgmax = torch.zeros_like(v)
                            vArgmax[vArgmaxIndex] = 1.

                        self.attributes["variableSet"][localArgmaxKeyInVariableSet] = vArgmax

            # check if we already processed all keys using skeleton
            if not inferLocalKeys:
                continue

            # ---- loop through dns (LOCAL CALCULATION MODE)
            # IMPORTANT: Each datanode is processed INDEPENDENTLY without comparing across datanodes
            # Each datanode finds its own local argmax/softmax within its own values
            # findDatanodes is a full graph traversal with quadratic membership
            # checks; reuse the builder's per-root-concept cache (shared with
            # domiknows.graph.candidates.findDatanodesForRootConcept).
            cRootName = cRoot if isinstance(cRoot, str) else cRoot.name
            dnsCache = self.myBuilder["DataNodesConcepts"] if (self.myBuilder is not None and "DataNodesConcepts" in self.myBuilder) else None
            if dnsCache is not None and cRootName in dnsCache:
                dns = dnsCache[cRootName]
            else:
                dns = self.findDatanodes(select = cRoot)
                if dnsCache is not None:
                    dnsCache[cRootName] = dns
            if not dns:
                continue

            vs = []

            for dn in dns:
                if needSoftmax:
                    keySoftmax = "<" + c[0].name + ">/local/softmax"

                    if not dn.hasAttribute(keySoftmax):
                        # Get this datanode's values only (no cross-datanode comparison)
                        v = dn.getAttribute(c[0])

                        # check if v is None or not a tensor
                        if v is None or not torch.is_tensor(v):
                            continue

                        if not(isinstance(v, torch.FloatTensor) or isinstance(v, torch.cuda.FloatTensor)):
                            v = v.float()

                        vSoftmaxT = torch.nn.functional.softmax(v, dim=-1)
                        dn.attributes[keySoftmax] = vSoftmaxT.squeeze(0)

                if "normalizedProb" in keys:
                    keyNormalizedProb = "<" + c[0].name + ">/local/normalizedProb"
                    if not dn.hasAttribute(keyNormalizedProb): # Already calculated ?
                        vSoftmaxT = dn.getAttribute(keySoftmax)

                        # Clamps the softmax probabilities
                        vector = torch.clamp(vSoftmaxT, min=1e-18, max=1 - 1e-18)

                        # Calculates their entropy;
                        entropy = torch.distributions.Categorical(torch.log(vector)).entropy() / vector.shape[0]

                        # Multiplies the reverse of entropy to the vector divided by its mean value. P
                        vNormalizedProbT = (1/entropy.item()) * (vector/torch.mean(vector))

                        dn.attributes[keyNormalizedProb] = vNormalizedProbT

                if "normalizedProbAcc" in keys:
                    keyNormalizedProb = "<" + c[0].name + ">/local/normalizedProbAcc"
                    if not dn.hasAttribute(keyNormalizedProb): # Already calculated ?
                        vSoftmaxT = dn.getAttribute(keySoftmax)

                        # Clamps the softmax probabilities
                        vector = torch.clamp(vSoftmaxT, min=1e-18, max=1 - 1e-18)

                        ### Calculate the multiplier factor
                        if Acc and c[0].name in Acc:
                            multiplier = pow(Acc[c[0].name], 4)
                        else:
                            multiplier = 1

                        # Calculates their entropy;
                        entropy = torch.distributions.Categorical(torch.log(vector)).entropy() / vector.shape[0]

                        # Multiplies the reverse of entropy to the vector divided by its mean value. P
                        vNormalizedProbT = (1/entropy.item()) * (vector/torch.mean(vector))

                        if multiplier != 1:
                            vNormalizedProbT = vNormalizedProbT * multiplier

                        dn.attributes[keyNormalizedProb] = vNormalizedProbT

                if "entropyNormalizedProbAcc" in keys:
                    keyNormalizedProb = "<" + c[0].name + ">/local/entropyNormalizedProbAcc"
                    if not dn.hasAttribute(keyNormalizedProb): # Already calculated ?
                        vSoftmaxT = dn.getAttribute(keySoftmax)

                        # Clamps the softmax probabilities
                        vector = torch.clamp(vSoftmaxT, min=1e-18, max=1 - 1e-18)

                        ### Calculate the multiplier factor
                        if Acc and c[0].name in Acc:
                            multiplier = pow(Acc[c[0].name], 4)
                        else:
                            multiplier = 1

                        # Calculates their entropy;
                        entropy = torch.distributions.Categorical(torch.log(vector)).entropy() / vector.shape[0]

                        # Multiplies the reverse of entropy to the vector divided by its mean value. P
                        vNormalizedProbT = (1/entropy.item()) * vector

                        if multiplier != 1:
                            vNormalizedProbT = vNormalizedProbT * multiplier

                        dn.attributes[keyNormalizedProb] = vNormalizedProbT

                if "normalizedJustAcc" in keys:
                    keyNormalizedProb = "<" + c[0].name + ">/local/normalizedJustAcc"
                    if not dn.hasAttribute(keyNormalizedProb): # Already calculated ?
                        vSoftmaxT = dn.getAttribute(keySoftmax)

                        ### Calculate the multiplier factor
                        if Acc and c[0].name in Acc:
                            multiplier = pow(Acc[c[0].name], 8)
                        else:
                            multiplier = 1

                        # Calculates their entropy;

                        # Multiplies the reverse of entropy to the vector divided by its mean value. P
                        vNormalizedProbT = vSoftmaxT

                        if multiplier != 1:
                            vNormalizedProbT = vNormalizedProbT * multiplier

                        dn.attributes[keyNormalizedProb] = vNormalizedProbT

                if "meanNormalizedProb" in keys:
                    keyNormalizedProb = "<" + c[0].name + ">/local/meanNormalizedProb"
                    if not dn.hasAttribute(keyNormalizedProb): # Already calculated ?
                        vSoftmaxT = dn.getAttribute(keySoftmax)

                        vector = vSoftmaxT

                        # Multiplies the reverse of entropy to the vector divided by its mean value. P
                        vNormalizedProbT = vector/torch.mean(vector)

                        dn.attributes[keyNormalizedProb] = vNormalizedProbT

                if "normalizedProbAll" in keys:
                    keyNormalizedProb = "<" + c[0].name + ">/local/normalizedProbAll"
                    if not dn.hasAttribute(keyNormalizedProb): # Already calculated ?
                        vSoftmaxT = dn.getAttribute(keySoftmax)

                        # Clamps the softmax probabilities
                        vector = torch.clamp(vSoftmaxT, min=1e-18, max=1 - 1e-18)

                        # Calculates their entropy;
                        entropy = torch.distributions.Categorical(torch.log(vector)).entropy() / vector.shape[0]

                        signs = vector - torch.mean(vector)
                        signs[signs < 0] = -1
                        signs[signs >= 0] = +1
                        adjustment = signs * torch.pow(vector - torch.mean(vector), 4)

                        # Multiplies the reverse of entropy to the vector divided by its mean value. P
                        vNormalizedProbT = (1/entropy.item()) * (vector/torch.mean(vector)) + adjustment

                        dn.attributes[keyNormalizedProb] = vNormalizedProbT

                if "meanNormalizedProbStd" in keys:
                    keyNormalizedProb = "<" + c[0].name + ">/local/meanNormalizedProbStd"
                    if not dn.hasAttribute(keyNormalizedProb): # Already calculated ?
                        vSoftmaxT = dn.getAttribute(keySoftmax)

                        vector = vSoftmaxT

                        signs = vector - torch.mean(vector)
                        signs[signs < 0] = -1
                        signs[signs >= 0] = +1
                        adjustment = signs * torch.pow(vector - torch.mean(vector), 2)

                        # Multiplies the reverse of entropy to the vector divided by its mean value. P
                        vNormalizedProbT = (adjustment/torch.pow(torch.mean(vector), 2))

                        dn.attributes[keyNormalizedProb] = vNormalizedProbT

                if "argmax" in keys:
                    keyArgmax = "<" + c[0].name + ">/local/argmax"
                    if not dn.hasAttribute(keyArgmax):
                        # LOCAL ARGMAX: Find max within THIS datanode's values only
                        # (not comparing with other datanodes)
                        v = dn.getAttribute(c[0])
                        
                        # Check if v is None or not a tensor
                        if v is None or not torch.is_tensor(v):
                            continue
                        
                        # Create argmax tensor matching original shape
                        vArgmax = torch.zeros_like(v)
                        # Find which position within this datanode has the max value
                        vArgmaxIndex = torch.argmax(v).item()
                        
                        # Use flat indexing to safely set value
                        vArgmax.view(-1)[vArgmaxIndex] = 1.
                        
                        # Squeeze only if original had batch dimension of 1
                        if v.shape[0] == 1 and v.dim() > 1:
                            vArgmax = vArgmax.squeeze(0)
                        
                        dn.attributes[keyArgmax] = vArgmax

        endInferLocal = perf_counter()
        elapsedInferLocalInMs = (endInferLocal - startInferLocal) * 1000
        self.myLoggerTime.info('Infer Local Probabilities - keys: %s, time: %dms', keys, elapsedInferLocalInMs)

    def incrementalInference(self, *concepts, mode="ilp", **options):
        """Create a persistent inference session for automatic graph updates.

        Use session.infer(changes=None, populate=True), or populate=False for
        detached results. Close the session or use it as a context manager.
        """
        from domiknows.solver.incremental import IncrementalInferenceSession
        return IncrementalInferenceSession(self, concepts, mode=mode, **options)

    def explainInference(self, *concepts, mode="ilp", queries=None, **options):
        """Return isolated grounded diagnostics; existing predictions are untouched.

        Batch roots return a list of ExplanationReports in sample order.
        Counterfactual assignments map IDs from report predictions to binary
        bool values or EnumConcept class names. See solver/explanation/README.md.
        """
        from domiknows.solver.explanation.session import explain
        return explain(self, concepts, mode=mode, queries=queries, **options)

    def inferILPResults(self, *_conceptsRelations, key=("local", "softmax"),
                        fun=None, epsilon=0.00001, minimizeObjective=False,
                        ignorePinLCs=False, Acc=None, compiled=True):
        """
        Calculate ILP (Integer Linear Programming) prediction for a data graph using this instance as the root.
        Based on the provided list of concepts and relations, it initiates ILP solving procedures.

        Parameters:
        - *_conceptsRelations: tuple
            The concepts and relations used for inference.
        - key: tuple, optional
            The key to specify the inference method, default is ("local", "softmax").
        - fun: function, optional
            Function applied to objective probabilities. For hypothesis-aware
            executable inference, ``None`` uses log probability so maximizing
            the additive objective selects the MAP constrained world. For
            legacy ILP without active executable constraints, ``None`` keeps
            the established raw-probability objective.
        - epsilon: float, optional
            The small value used for any needed approximations, default is 0.00001.
        - minimizeObjective: bool, optional
            Whether to minimize the objective function during ILP, default is False.
        - ignorePinLCs: bool, optional
            Whether to ignore pin constraints, default is False.
        - Acc: object, optional
            An accumulator for collecting results, default is None.

        Raises:
        - DataNodeError: When no concepts or relations are found for inference.

        Returns:
        - None: This function operates in-place and does not return a value.
        """

        if not _conceptsRelations:
            _DataNode__Logger.info('Called with empty list of concepts and relations for inference.')
        else:
            _DataNode__Logger.info(f'Called with the following list of concepts and relations for inference: {[x.name if isinstance(x, Concept) else x for x in _conceptsRelations]}')

        # Check if a full data node is created; if not, create it as it's needed for ILP inference
        if self.myBuilder:
            self.myBuilder.createFullDataNode(self)

        # Collect all relevant concepts and relations from the data graph
        _conceptsRelations = self.collectConceptsAndRelations(_conceptsRelations)

        if not _conceptsRelations:
            _DataNode__Logger.error(f'No concepts or relations found for inference in the provided DataNode {self}.')
            raise DataNode.DataNodeError(f'No concepts or relations found for inference in the provided DataNode {self}.')
        else:
            _DataNode__Logger.info(f'Found the following set of concepts and relations for inference: {[x[1] if isinstance(x, tuple) else x for x in _conceptsRelations]}')

        myILPOntSolver, conceptsRelations = self.getILPSolver(_conceptsRelations)

        _DataNode__Logger.info("Initiating ILP solver")

        if "local" in key:
            keys = (key[1],)
            self.inferLocal(keys=keys, Acc=Acc)

        def _infer_single_ilp_target(target_dn):
            active_executable_names = (
                target_dn.getActiveExecutableConstraintNames()
            )
            if not active_executable_names:
                # A previous hypothesis-aware inference may have populated
                # answers on a reused DataNode. Legacy inference has no
                # executable answer, so remove those stale values first.
                target_dn._clearExecutableConstraintAnswers()
                myILPOntSolver.calculateILPSelection(
                    target_dn,
                    *conceptsRelations,
                    key=key,
                    fun=fun,
                    epsilon=epsilon,
                    minimizeObjective=minimizeObjective,
                    ignorePinLCs=ignorePinLCs,
                    compiled=compiled,
                )
                return

            # Keep graph-level active flags synchronized for diagnostics and
            # other executable-constraint consumers.  The label values
            # themselves are not used to select an inference hypothesis.
            target_dn.setActiveExecutableLCs()

            from domiknows.solver.answerModule import AnswerSolver

            _DataNode__Logger.info(
                "Running hypothesis-aware ILP inference for active "
                "executable constraints: %s",
                sorted(active_executable_names),
            )
            answer_solver = AnswerSolver(
                target_dn.graph,
                solver=myILPOntSolver,
                compiled=compiled,
            )
            answer_solver.solve_active_constraints(
                target_dn,
                active_executable_names,
                conceptsRelations,
                key=key,
                fun=fun,
                epsilon=epsilon,
                minimize_objective=minimizeObjective,
                ignore_pin_lcs=ignorePinLCs,
                populate=True,
                raise_on_infeasible=True,
            )

        startILPInfer = perf_counter()
        if (
            self.graph.batch is not None
            and self.ontologyNode == self.graph.batch
            and 'contains' in self.relationLinks
        ):
            batchConcept = self.graph.batch
            self.myLoggerTime.info(f'Batch processing ILP for {batchConcept}')

            for batchIndex, dn in enumerate(self.relationLinks['contains']):
                startILPBatchStepInfer = perf_counter()
                _infer_single_ilp_target(dn)
                endILPBatchStepInfer = perf_counter()

                elapsed = endILPBatchStepInfer - startILPBatchStepInfer
                if elapsed > 1:
                    self.myLoggerTime.info(f'Finished step {batchIndex} for batch ILP Inference - time: {elapsed:.2f}s')
                else:
                    self.myLoggerTime.info(f'Finished step {batchIndex} for batch ILP Inference - time: {elapsed*1000:.2f}ms')
        else:
            _infer_single_ilp_target(self)

        endILPInfer = perf_counter()

        elapsed = endILPInfer - startILPInfer
        if elapsed > 1:
            self.myLoggerTime.info(f'Completed ILP Inference - total time: {elapsed:.2f}s')
        else:
            self.myLoggerTime.info(f'Completed ILP Inference - total time: {elapsed*1000:.2f}ms')

        self.myLoggerTime.info('')

    def inferExecutableResults(
        self,
        *_conceptsRelations,
        mode='tnorm',
        tnorm='P',
        counting_tnorm=None,
        threshold=0.5,
        key=('local', 'softmax'),
        constraints=None,
        queries=None,
        queryNamespace=None,
        populate=True,
        circuitBackend=None,
        circuitMaxNodes=None,
        circuitSizeLimitAction=None,
        circuitAggregation='joint',
        compiled=True,
        Acc=None,
        fun=None,
        epsilon=0.00001,
        minimizeObjective=False,
        ignorePinLCs=False,
    ):
        """Infer executable answers through the selected inference backend.

        The executable DSL is evaluated over the DataNode's local
        probabilities. ``mode='tnorm'`` uses differentiable fuzzy traversal;
        ``mode='circuit'`` uses exact weighted model counting; and
        ``mode='ilp'`` delegates to :meth:`inferILPResults`. Active constraints
        are selected by ``ELC*/label`` attributes unless ``constraints``
        explicitly supplies one or more executable names. ``queries`` instead
        accepts one temporary DSL string, logical constraint/executable object,
        or an ordered mapping of public names to expressions. Temporary queries
        exclude registered executable constraints and are removed before this
        method returns.

        Returns an ordered mapping per sample. Each entry includes a native
        ``answer``, the selected answer's native-float ``probability``, and a
        CPU tensor ``distribution``. ILP mode returns ``None`` for the latter
        two fields because its optimization objective is not a calibrated
        probability. For a configured batch root, returns a list of mappings
        in batch order.

        For registered queries, ``populate=True`` writes ``ELC*/answer`` and
        ``ELC*/probability`` beside the activation label. ``populate`` does not
        apply to ad hoc queries: they are always ephemeral and return-only.
        The label value never forces the inferred answer.
        """
        if self.myBuilder:
            self.myBuilder.createFullDataNode(self)

        if queries is not None and constraints is not None:
            raise ValueError("queries and constraints are mutually exclusive")
        if queries is None and queryNamespace is not None:
            raise ValueError(
                "queryNamespace can only be used together with queries"
            )

        if queries is not None:
            concepts_relations = self.collectConceptsAndRelations(
                _conceptsRelations
            )
            if not concepts_relations:
                raise DataNode.DataNodeError(
                    f'No concepts or relations found for inference in {self}.'
                )
            solver, concepts_relations = self.getILPSolver(
                concepts_relations
            )

            is_batch = (
                self.graph.batch is not None
                and self.ontologyNode == self.graph.batch
                and 'contains' in self.relationLinks
            )
            targets = (
                list(self.relationLinks['contains'])
                if is_batch
                else [self]
            )

            from domiknows.solver.executableInference import (
                AdHocExecutableQueries,
            )

            with AdHocExecutableQueries(
                self.graph,
                targets,
                solver,
                queries,
                query_namespace=queryNamespace,
            ) as ad_hoc:
                if mode == 'ilp':
                    ad_hoc.prepare_ilp()

                def infer_ad_hoc_target(target_dn):
                    return target_dn.inferExecutableResults(
                        *_conceptsRelations,
                        mode=mode,
                        tnorm=tnorm,
                        counting_tnorm=counting_tnorm,
                        threshold=threshold,
                        key=key,
                        constraints=tuple(
                            ad_hoc.public_to_internal.values()
                        ),
                        populate=(mode == 'ilp'),
                        circuitBackend=circuitBackend,
                        circuitMaxNodes=circuitMaxNodes,
                        circuitSizeLimitAction=circuitSizeLimitAction,
                        circuitAggregation=circuitAggregation,
                        compiled=compiled,
                        Acc=Acc,
                        fun=fun,
                        epsilon=epsilon,
                        minimizeObjective=minimizeObjective,
                        ignorePinLCs=ignorePinLCs,
                    )

                if is_batch:
                    # DataNode traversal follows both relation and impact links.
                    # Detach the batch membership while evaluating so one row
                    # cannot discover sibling samples through their parent.
                    saved_children = list(self.relationLinks['contains'])
                    saved_impacts = {
                        target: list(target.impactLinks.get('contains', []))
                        for target in targets
                    }
                    self.relationLinks['contains'] = []
                    for target in targets:
                        target.impactLinks['contains'] = [
                            parent
                            for parent in target.impactLinks.get('contains', [])
                            if parent is not self
                        ]
                    try:
                        internal_results = [
                            infer_ad_hoc_target(target) for target in targets
                        ]
                    finally:
                        self.relationLinks['contains'] = saved_children
                        for target, impacts in saved_impacts.items():
                            target.impactLinks['contains'] = impacts
                else:
                    internal_results = infer_ad_hoc_target(self)
                return ad_hoc.remap_results(internal_results)

        if constraints is None:
            requested_names = None
        elif isinstance(constraints, str):
            requested_names = {constraints}
        else:
            requested_names = set(constraints)

        if mode == 'ilp':
            if not populate:
                raise ValueError(
                    "mode='ilp' requires populate=True because "
                    "inferILPResults operates in place"
                )

            is_batch = (
                self.graph.batch is not None
                and self.ontologyNode == self.graph.batch
                and 'contains' in self.relationLinks
            )
            targets = (
                list(self.relationLinks['contains'])
                if is_batch
                else [self]
            )

            if requested_names is not None:
                for target_dn in targets:
                    active_names = (
                        target_dn.getActiveExecutableConstraintNames()
                    )
                    if requested_names != active_names:
                        raise ValueError(
                            "mode='ilp' evaluates all constraints activated by "
                            "ELC*/label; constraints must exactly match the "
                            f"active names {sorted(active_names)}"
                        )

            self.inferILPResults(
                *_conceptsRelations,
                key=key,
                fun=fun,
                epsilon=epsilon,
                minimizeObjective=minimizeObjective,
                ignorePinLCs=ignorePinLCs,
                Acc=Acc,
                compiled=compiled,
            )

            def collect_ilp_results(target_dn):
                from domiknows.graph.logicalConstrain import miotaL, queryL

                active_names = (
                    target_dn.getActiveExecutableConstraintNames()
                )
                constraint_dn = target_dn._getExecutableConstraintDataNode()
                results = OrderedDict()
                for name, executable in target_dn.graph.executableLCs.items():
                    if name not in active_names:
                        continue
                    answer_key = f'{name}/answer'
                    if (
                        constraint_dn is None
                        or answer_key not in constraint_dn.attributes
                    ):
                        raise RuntimeError(
                            f"ILP inference did not persist an answer for {name}"
                        )

                    lc = executable.innerLC
                    if isinstance(lc, sumL):
                        result_type = 'count'
                    else:
                        if isinstance(lc, queryL):
                            result_type = (
                                'multi_query'
                                if lc.is_multi_answer
                                else 'query'
                            )
                        elif isinstance(lc, miotaL):
                            result_type = 'selection'
                        else:
                            result_type = 'boolean'

                    result = {
                        'type': result_type,
                        'answer': constraint_dn.attributes[answer_key],
                        'probability': None,
                        'distribution': None,
                        'mode': 'ilp',
                        'exact': None,
                    }
                    if isinstance(lc, queryL):
                        result['classNames'] = list(lc._subclass_names)
                    results[name] = result
                return results

            ilp_results = [
                collect_ilp_results(target_dn) for target_dn in targets
            ]
            return ilp_results if is_batch else ilp_results[0]

        concepts_relations = self.collectConceptsAndRelations(
            _conceptsRelations
        )
        if not concepts_relations:
            raise DataNode.DataNodeError(
                f'No concepts or relations found for inference in {self}.'
            )

        solver, concepts_relations = self.getILPSolver(concepts_relations)

        if isinstance(key, (tuple, list)) and 'local' in key:
            local_key_index = key.index('local') + 1
            if local_key_index < len(key):
                self.inferLocal(keys=(key[local_key_index],), Acc=Acc)
        elif isinstance(key, str) and 'local' in key:
            self.inferLocal(Acc=Acc)

        from domiknows.solver.executableInference import ExecutableInference

        evaluator = ExecutableInference(
            solver,
            mode=mode,
            tnorm=tnorm,
            counting_tnorm=counting_tnorm,
            threshold=threshold,
            circuit_backend=circuitBackend,
            circuit_max_nodes=circuitMaxNodes,
            circuit_size_limit_action=circuitSizeLimitAction,
            circuit_aggregation=circuitAggregation,
            compiled=compiled,
        )

        def infer_target(target_dn):
            if populate:
                target_dn._clearExecutableConstraintAnswers()

            if requested_names is None:
                names = target_dn.getActiveExecutableConstraintNames()
                target_dn.setActiveExecutableLCs()
            else:
                unknown = requested_names.difference(
                    target_dn.graph.executableLCs
                )
                if unknown:
                    raise ValueError(
                        'Unknown executable constraints: '
                        + ', '.join(sorted(unknown))
                    )
                names = requested_names
                for name, executable in target_dn.graph.executableLCs.items():
                    executable.active = name in names

            results = evaluator.infer(
                target_dn,
                names,
                concepts_relations,
                key=key,
            )
            if populate:
                target_dn._writeExecutableConstraintResults(results)
            return results

        if (
            self.graph.batch is not None
            and self.ontologyNode == self.graph.batch
            and 'contains' in self.relationLinks
        ):
            return [infer_target(dn) for dn in self.relationLinks['contains']]

        return infer_target(self)

    def inferGBIResults(self, *_conceptsRelations, model, kwargs):
        """
        Infer Grounded Belief Inference (GBI) results based on given concepts and relations.

        Parameters:
        - _conceptsRelations: tuple or list
            Concepts and relations for which GBI is to be calculated. If empty, collects all from the graph.
        - model: object
            Solver model to be used in the GBI calculation.

        Returns:
        None. The function modifies the state of the `self.graph` object to store GBI results.

        Logging:
        - Logs whether the function was called with an empty or non-empty list of concepts and relations.
        - Logs other debug and informational messages.

        Side Effects:
        - Modifies the state of the `self.graph` object to store GBI results.
        """
        if len(_conceptsRelations) == 0:
            _DataNode__Logger.info('Called with empty list of concepts and relations for inference')
        else:
            _DataNode__Logger.info('Called with - %s - list of concepts and relations for inference'%([x.name if isinstance(x, Concept) else x for x in _conceptsRelations]))

        # Check if concepts and/or relations have been provided for inference, if provide translate then to tuple concept info form
        _conceptsRelations = self.collectConceptsAndRelations(_conceptsRelations) # Collect all concepts and relations from graph as default set

        from domiknows.program.model.gbi import GBIModel
        from inspect import signature
        cmodelSignature = signature(GBIModel.__init__)

        cmodelKwargs = {}
        for param in cmodelSignature.parameters.values():
            paramName = param.name
            if paramName in kwargs:
                cmodelKwargs[paramName] = kwargs[paramName]

        myGBIModel = GBIModel(self.graph, solver_model=model, **cmodelKwargs)
        myGBIModel.calculateGBISelection(self, _conceptsRelations)

    def verifyResultsLC(self, key="/local/argmax", compiled=True):
        """
        Verify the results of ILP (Integer Linear Programming) by checking the percentage of
        results satisfying each logical constraint (LC).

        Parameters:
        - key: str, optional
            Specifies the method used for verification. Supported keys are those containing "local" or "ILP".
            Default is "/local/argmax".

        Raises:
        - DataNodeError: When an unsupported key is provided.

        Returns:
        - verifyResult: object
            The result of the verification, typically a data structure containing percentages of
            results that satisfy each logical constraint.
        """
        myilpOntSolver, _ = self.getILPSolver(conceptsRelations = self.collectConceptsAndRelations())
        myilpOntSolver.current_device = self.current_device
        verifier = getattr(myilpOntSolver, '_logical_constraint_verifier', None)
        if verifier is None:
            verifier = LogicalConstraintVerifier(myilpOntSolver)
            myilpOntSolver._logical_constraint_verifier = verifier
        
        # Check if full data node is created and create it if not
        if self.myBuilder != None:
            self.myBuilder.createFullDataNode(self)

        if "local" in key:
            self.inferLocal(keys=[key])
        elif "ILP" in key:
            self.infer()
        else:
            _DataNode__Logger.error("Not supported key %s for verifyResultsLC"%(key))

        verifyResult = verifier.verifyResults(self, key=key, compiled=compiled)

        return verifyResult

    def verifySingleConstraint(self, lcName, key="/local/argmax", label=None,
                               compiled=True):
        """
        Verify a single logical constraint against model predictions.
        
        This method evaluates how well the model's predictions satisfy a specific logical
        constraint identified by name. It operates on discrete predictions (e.g., argmax 
        results) rather than probability distributions, providing binary satisfaction metrics.
        
        Args:
            lcName: The name of the logical constraint to verify
            key: Attribute key for accessing predictions in datanodes.
                 Default: "/local/argmax" for discrete predicted labels
            
        Returns:
            dict: Verification result for the constraint with structure:
                {
                    'verifyList': [[bool, ...], ...],  # Satisfaction per instance
                    'satisfied': float,                 # Overall satisfaction % (0-100)
                    'ifVerifyList': [[bool, ...], ...], # (ifL/forAllL only) Filtered list
                    'ifSatisfied': float,               # (ifL/forAllL only) Conditional satisfaction % (0-100, or NaN if no antecedent is True)
                    'elapsedInMsLC': float              # Processing time in milliseconds
                }
                
        Raises:
            DataNodeError: If the constraint is not found or ILP solver is not initialized.
        """
        myilpOntSolver, _ = self.getILPSolver(conceptsRelations=self.collectConceptsAndRelations())
        myilpOntSolver.current_device = self.current_device
        verifier = getattr(myilpOntSolver, '_logical_constraint_verifier', None)
        if verifier is None:
            verifier = LogicalConstraintVerifier(myilpOntSolver)
            myilpOntSolver._logical_constraint_verifier = verifier
        
        # Check if full data node is created and create it if not
        if self.myBuilder is not None:
            self.myBuilder.createFullDataNode(self)

        if "local" in key:
            self.inferLocal(keys=[key])
        elif "ILP" in key:
            self.infer()
        else:
            _DataNode__Logger.error("Not supported key %s for verifySingleConstraint" % (key))
            raise DataNode.DataNodeError("Not supported key %s for verifySingleConstraint" % (key))

        # Find the constraint by name
        lc = None
        for graph in myilpOntSolver.myGraph:
            if lcName in graph.logicalConstrains:
                lc = graph.logicalConstrains[lcName]
                break
        if lc is None:
            for graph in myilpOntSolver.myGraph:
                if lcName in graph.executableLCs:
                    lc = graph.executableLCs[lcName]
                    lc = lc.innerLC  # Get the inner logical constraint
                    break
        
        if lc is None:
            _DataNode__Logger.error("Constraint %s not found" % (lcName))
            raise DataNode.DataNodeError("Constraint %s not found" % (lcName))
        
        myBooleanMethods = myilpOntSolver.booleanMethodsCalculator
        myBooleanMethods.current_device = self.current_device
        
        return verifier.verifySingleConstraint(
            lc, myBooleanMethods, self, key, label=label,
            compiled=compiled)
   
    def _prepareLcLossContext(self, tnorm='P', counting_tnorm=None):
        """
        Prepare shared context for calculating individual LC losses.
        
        Performs expensive setup once: creates full datanode, gets ILP solver,
        runs inferLocal, sets active LCs, and initializes the LossCalculator.
        
        Returns:
            dict with keys: 'solver', 'lossCalculator', 'lc_map'
                - solver: the ILP solver instance
                - lossCalculator: initialized LossCalculator ready for single-LC calls
                - lc_map: dict mapping lcName -> lc object (from all graphs)
        """
        self.myBuilder.createFullDataNode(self)

        myilpOntSolver, _ = self.getILPSolver(
            conceptsRelations=self.collectConceptsAndRelations()
        )
        myilpOntSolver.current_device = self.current_device
        self.inferLocal()

        myBooleanMethods = myilpOntSolver.myLcLossBooleanMethods
        myBooleanMethods.current_device = self.current_device
        myBooleanMethods.current_dtype = myilpOntSolver.constraintConstructor.current_dtype

        self.setActiveExecutableLCs()

        lossCalculator = LossCalculator(myilpOntSolver)

        # Build lookup: lcName -> lc for all graphs
        lc_map = {}
        for graph in myilpOntSolver.myGraph:
            for _, lc in graph.logicalConstrains.items():
                lc_map[lc.lcName] = lc
            for name, elc in graph.executableLCs.items():
                if name not in lc_map and hasattr(elc, 'innerLC'):
                    lc_map[name] = elc.innerLC

        return {
            'solver': myilpOntSolver,
            'lossCalculator': lossCalculator,
            'lc_map': lc_map,
        }

    def calculateSingleLcLoss(self, lcName, tnorm='P', counting_tnorm=None, _context=None, label=None):
        """
        Calculate loss for a single logical constraint by name.

        Parameters:
        - lcName: str
            The name of the logical constraint to calculate loss for.
        - tnorm: str, optional
            Fallback t-norm for unknown constraint types. Default is 'P'.
        - counting_tnorm: str, optional
            If provided, override t-norm for counting constraints. Default is None.
        - _context: dict, optional
            Pre-built context from _prepareLcLossContext(). If None, context is
            created on the fly (expensive if called in a loop).
        - labels: dict, optional

        Returns:
        - dict: Loss info dictionary for the constraint with keys:
            'lc', 'tnorm_used', 'constraint_type', 'lossTensor',
            'loss', 'conversionSigmoid', 'expectedCount' (counting only),   
            'elapsedInMsLC'

        Raises:
        - DataNodeError: When the constraint is not found.
        """
        if _context is None:
            _context = self._prepareLcLossContext(tnorm, counting_tnorm)

        lc_map = _context['lc_map']
        lossCalculator = _context['lossCalculator']

        lc = lc_map.get(lcName)
        if lc is None:
            _DataNode__Logger.error("Constraint %s not found" % (lcName))
            raise DataNode.DataNodeError("Constraint %s not found" % (lcName))
        
        result = lossCalculator.calculate_single_lc_loss( lc, self, "/local/softmax", tnorm, counting_tnorm, label=label)

        if result is None:
            _DataNode__Logger.warning(
                "Constraint %s was skipped (inactive or fixed)" % (lcName)
            )
            return {
                'lc': lc, 'loss': None, 'conversionSigmoid': None,
                'elapsedInMsLC': 0.0
            }

        return result
    
    def calculateLcLoss(self, tnorm='P', counting_tnorm=None, sample=False, sampleSize=0,
                        sampleGlobalLoss=False, compiled=False, circuit=False,
                        circuitBackend=None, circuitMaxNodes=None,
                        circuitSizeLimitAction=None, circuitAggregation=None,
                        includeExecutable=False, includeGlobal=True):
        """
        Calculate the loss for logical constraints (LC) based on various t-norms.

        Each constraint's certainty ``p`` scales its loss contribution.
        Omitted ``p`` defaults to full weight. Sample-mode ``lossTensor`` entries
        are sample probability masses used to form the sampled objective.

        Parameters:
        - tnorm: str, optional
            Specifies the t-norm used for calculations. Supported t-norms are 'L' (Lukasiewicz),
            'G' (Godel), and 'P' (Product). Default is 'P'.
        - sample: bool, optional
            Specifies whether sampling is to be used. Default is False.
        - sampleSize: int, optional
            Specifies the sample size if sampling is enabled. A value of -1 indicates Semantic Sample.
            Default is 0.
        - sampleGlobalLoss: bool, optional
            Specifies whether to calculate the global loss in case of sampling. Default is False.
        - compiled: bool, optional
            Reuse compiled formula and candidate/path plans. Fuzzy loss also
            batches probability gathers; sampling and circuit modes preserve
            their native leaves while avoiding repeated formula traversal.
        - circuit: bool, optional
            Compile each active head constraint to an exact logical circuit and
            return differentiable ``-log(weighted_model_count)`` losses.
        - circuitBackend, circuitMaxNodes, circuitSizeLimitAction: optional
            Configure the circuit implementation (``auto``, ``pysdd``, or
            ``bdd``), node budget, and budget action (``raise`` or ``warn``).
        - includeExecutable: bool, optional
            Also score ``execute()``-wrapped constraints, which live in
            ``graph.executableLCs`` and are excluded by default so
            ``InferenceProgram`` does not double-count them. Enable when one
            number must cover every constraint (e.g. comparing against the
            exact-circuit path, which always iterates both populations).
        - includeGlobal: bool, optional
            Include constraints stored in ``graph.logicalConstrains``. Disable
            this with ``includeExecutable=True`` for an executable-only pass.
            Defaults to True.
        - circuitAggregation: str, optional
            ``'joint'`` (default) returns one ``-log P(all groundings hold)`` per
            constraint, preserving dependence between groundings that share a
            variable. ``'per_grounding'`` returns a ``[G]`` vector of
            ``-log P(grounding)``, which keeps the loss scale independent of the
            grounding count and is required by per-grounding dual mechanisms.

        Returns:
        - lcResult: object
            The calculated loss for logical constraints, typically a numeric value or data structure.

        Raises:
        - DataNodeError: When an unsupported tnorm is provided or other internal errors occur.
        """
        self.myBuilder.createFullDataNode(self)

        myilpOntSolver, conceptsRelations = self.getILPSolver(conceptsRelations=self.collectConceptsAndRelations())
        myilpOntSolver.current_device = self.current_device
        self.inferLocal()
        
        """Calculate loss values for logical constraints."""
        start = perf_counter()
                
        if sample and circuit:
            raise ValueError("sample and circuit loss modes are mutually exclusive")
        if circuit:
            lcLosses = myilpOntSolver.calculateCircuitLoss(
                self,
                backend=circuitBackend,
                max_nodes=circuitMaxNodes,
                size_limit_action=circuitSizeLimitAction,
                aggregation=circuitAggregation,
                compiled=compiled,
            )
        elif sample:
            sampleCalculator = None
            if compiled:
                sampleCalculator = getattr(
                    myilpOntSolver, '_compiled_sample_loss_calculator', None)
            if sampleCalculator is None:
                sampleCalculator = SampleLossCalculator(myilpOntSolver)
                if compiled:
                    myilpOntSolver._compiled_sample_loss_calculator = (
                        sampleCalculator)
            lcLosses = sampleCalculator.calculateSampleLoss(
                self, sampleSize, sampleGlobalLoss, conceptsRelations,
                compiled=compiled)
        elif compiled:
            from domiknows.solver.compiled import CompiledLossCalculator
            # Keep the graph-level formula plans on the solver across batches.
            # The calculator rebinds those immutable plans to this DataNode's
            # current prediction tensors for each call.
            lossCalculator = getattr(
                myilpOntSolver, '_compiled_loss_calculator', None)
            if lossCalculator is None:
                lossCalculator = CompiledLossCalculator(myilpOntSolver)
                myilpOntSolver._compiled_loss_calculator = lossCalculator
            lcLosses = lossCalculator.calculateLoss(
                self, tnorm, counting_tnorm,
                include_executable=includeExecutable,
                include_global=includeGlobal)
        else:
            lossCalculator = LossCalculator(myilpOntSolver)
            lcLosses = lossCalculator.calculateLoss(
                self, tnorm, counting_tnorm,
                include_executable=includeExecutable,
                include_global=includeGlobal)
        
        end = perf_counter()
        elapsedInS = end - start
        
        if elapsedInS > 1:
            self.myLoggerTime.info('End of Loss Calculation - total internal time: %fs' % (elapsedInS))
        else:
            elapsedInMs = (end - start) * 1000
            self.myLoggerTime.info('End of Loss Calculation - total internal time: %ims' % (elapsedInMs))
        
        [h.flush() for h in self.myLoggerTime.handlers]
        
        return lcLosses

    def getInferMetrics(self, *conceptsRelations, inferType='ILP', weight = None, average='binary'):
        """
        Calculate inference metrics for given concepts and relations.

        Parameters:
        - conceptsRelations: tuple or list
            Concepts and relations for which metrics are to be calculated. If empty, it collects all.
        - inferType: str, optional (default is 'ILP')
            The inference type to use. Can be 'ILP' or other types supported.
        - weight: torch.Tensor or None, optional
            Weight tensor to be used in the calculation.
        - average: str, optional (default is 'binary')
            Type of average to be used in metrics calculation. Can be 'binary', 'micro', etc.

        Returns:
        - result: dict
            Dictionary containing calculated metrics (TP, FP, TN, FN, P, R, F1) for each concept.

        Logging:
        - Various logs are printed for debugging and information.
        """
        if not conceptsRelations:
            _DataNode__Logger.info("Calling %s metrics with empty conceptsRelations"%(inferType))
            conceptsRelations = self.collectConceptsAndRelations(conceptsRelations) # Collect all concepts and relations from graph as default set
            _DataNode__Logger.info("Found conceptsRelations in DataNode- %s"%(conceptsRelations))
        else:
            _DataNode__Logger.info("Calling %s metrics with conceptsRelations - %s"%(inferType, conceptsRelations))

        weightOriginal = weight
        if weight is None:
            weight = torch.tensor(1)
        else:
            _DataNode__Logger.info("Using weight %s"%(weight))

        # Will store calculated metrics an related data
        result = {}
        tp, fp, tn, fn  = [], [], [], []
        isBinary = False
        isMulticlass = False
        isMulticlassLabel = False

        # Calculate metrics for each provided concept
        for cr in conceptsRelations:
            # Check format of concepts and translate them to tuple in order to accommodate multiclass concepts
            if not isinstance(cr, tuple): # Not tuple concept form yet
                if not isinstance(cr, Concept): # If string find the corresponding concept
                    cr = self.findConcept(cr)

                    if cr is None: # Sting mapping to concept is not found
                        _DataNode__Logger.error("% string is not a concept - not able to calculate metrics"%(cr))
                        continue
                elif isinstance(cr, EnumConcept): # Multiclass mapping to concept tuple form
                    cr = (cr, cr.name, None, len(cr.enum))
                elif isinstance(cr, Concept): # Binary mapping to tuple concept form
                    cr = (cr, cr.name, None, 1)
                else:
                    _DataNode__Logger.error("% string is not a concept - not able to calculate metrics"%(cr))
                    continue

            _DataNode__Logger.info("Calculating metrics for concept %s"%(cr[0]))

            # Collect date for metrics from DataNode
            preds = self.collectInferredResults(cr, inferType)
            labelsR = self.collectInferredResults(cr, 'label')

            # Check if not empty
            if preds is None:
                _DataNode__Logger.warning("Concept %s has predictions data None - not able to calculate metrics"%(cr[1]))
                continue
            else:
                _DataNode__Logger.info("Concept %s predictions from DataNode %s"%(cr[1], preds))

            if labelsR is None:
                _DataNode__Logger.warning("Concept %s has labels None - not able to calculate metrics"%(cr[1]))
                continue
            else:
                _DataNode__Logger.info("Concept %s labels from DataNode %s"%(cr[1], labelsR))

            if not torch.is_tensor(preds):
                _DataNode__Logger.error("Concept %s labels is not a Tensor - not able to calculate metrics"%(cr[1]))
                continue

            if not torch.is_tensor(labelsR):
                _DataNode__Logger.error("Concept %s predictions is not a Tensor - not able to calculate metrics"%(cr[1]))
                continue

            # Move to CPU (.cpu() is a no-op if already on CPU)
            preds = preds.cpu()
            labelsR = labelsR.cpu()

            # Translate labels - if provided as True/False to long
            labels = torch.clone(labelsR)
            labels = labels.long()
            preds = preds.long()

            # -- Multiclass processing

            # Check if concept is a label from Multiclass
            if cr[2] is not None: # Multiclass label given multiclass index (cr[2])
                isMulticlassLabel = True
                average = None
                labelsList = [i for i in range(cr[3])]
                _DataNode__Logger.info("Index of class Labels %s is %s"%(cr[1], cr[2]))
            # Check if concept is a  Multiclass
            elif (cr[2] is None) and cr[3] > 1: # Multiclass general without index (cr[2]) - called by the IML model forward method
                isMulticlass = True
                average = "micro"
                labelsList = [i for i in range(cr[3])]
                if preds.shape[0] == len(labelsR):
                    predsOriginal = preds
                    preds = torch.nonzero(preds, as_tuple=True)[1]

                    if preds.shape[0] != len(labelsR):
                        _DataNode__Logger.warning("Concept %s predictions tensor has some predictions not calculated - %s"%(cr[1], predsOriginal))

                    _DataNode__Logger.info("Concept %s is Multiclass "%(cr[1]))
                    _DataNode__Logger.info("Using average %s for Multiclass metrics calculation"%(average))

                else:
                    _DataNode__Logger.error("Incompatible lengths for %s between inferred results %s and labels %s"%(cr[1], len(preds), len(labelsR)))
                    continue

                _DataNode__Logger.info("Calculating metrics for all class Labels of  %s "%(cr[1]))
                multiclassLabels = cr[0].enum
                result = self.getInferMetrics(*multiclassLabels, inferType=inferType, weight = weightOriginal, average=average)
            else:
                isBinary = True
                labelsList = None

            # ---

            # Check if date prepared correctly
            if preds.dim() != 1:
                _DataNode__Logger.error("Concept %s predictions is Tensor with dimension %s > 1- not able to calculate metrics"%(cr[1], preds.dim()))
                continue

            if labels.dim() != 1:
                _DataNode__Logger.error("Concept %s labels is Tensor with dimension %s > 1- not able to calculate metrics"%(cr[1], labels.dim()))
                continue

            if  preds.size()[0] != labels.size()[0]:
                _DataNode__Logger.error("Concept %s labels size %s is not equal to prediction size %s - not able to calculate metrics"%(cr[1], labels.size()[0], preds.size()[0]))
                continue

            # Prepare the metrics result storage
            result[cr[1]] = {'cr': cr, 'inferType' : inferType, 'TP': torch.tensor(0.), 'FP': torch.tensor(0.), 'TN': torch.tensor(0.), 'FN': torch.tensor(0.)}

            # To numpy for sklearn
            labels = labels.numpy()
            preds = preds.numpy()

            import numpy as np
            if np.sum(labels) == 0:
                _DataNode__Logger.warning("Concept %s - found all zero labels %s"%(cr[1], labels))
            else:
                _DataNode__Logger.info("Concept %s - labels used for metrics calculation %s"%(cr[1], labels))
            result[cr[1]]['labels'] = labels

            if np.sum(preds) == 0:
                _DataNode__Logger.warning("Concept %s - found all zero predictions %s"%(cr[1], preds))
            else:
                _DataNode__Logger.info("Concept %s - Predictions used for metrics calculation %s"%(cr[1], preds))
            result[cr[1]]['preds'] = preds

            # Calculate confusion matrix
            try:
                if isMulticlass:
                    cm = metrics.confusion_matrix(labels, preds, labels=labelsList)
                elif isMulticlassLabel:
                    cm = metrics.multilabel_confusion_matrix(labels, preds, labels=labelsList)
                    cm = cm[cr[2]]
                elif isBinary:
                    cm = metrics.confusion_matrix(labels, preds)
                    _tn, _fp, _fn, _tp = cm.ravel()

                    tp.append(_tp)
                    result[cr[1]]['TP'] = _tp # true positive

                    fp.append(_fp)
                    result[cr[1]]['FP'] = _fp # false positive

                    tn.append(_tn)
                    result[cr[1]]['TN'] = _tn # true negative

                    fn.append(_fn)
                    result[cr[1]]['FN'] = _fn # false positive
                else:
                    pass

                result[cr[1]]['confusion_matrix'] = cm
                _DataNode__Logger.info("Concept %s confusion matrix %s"%(cr[1], result[cr[1]]['confusion_matrix']))
            except ValueError as ve: # Error when both labels and preds as zeros
                _DataNode__Logger.warning("Concept %s - both labels and predictions are all zeros - not able to calculate confusion metrics"%(cr[1]))

            # Calculate precision P - tp/(tp + fp)
            _p = metrics.precision_score(labels, preds, average=average, labels=labelsList, zero_division=0) # precision or positive predictive value (PPV)
            if isMulticlassLabel:
                _p = _p[cr[2]]
            result[cr[1]]['P'] = _p
            if _p == 0:
                _DataNode__Logger.warning("Concept %s precision %s"%(cr[1], _p))
            else:
                _DataNode__Logger.info("Concept %s precision %s"%(cr[1], _p))

            # Calculate recall R - tp/(tp + fn)
            _r = metrics.recall_score(labels, preds, average=average, labels=labelsList, zero_division=0) # recall, sensitivity, hit rate, or true positive rate (TPR)
            if isMulticlassLabel:
                _r = _r[cr[2]]
            result[cr[1]]['R'] = _r
            if _r == 0:
                _DataNode__Logger.warning("Concept %s recall %s"%(cr[1], _r))
            else:
                _DataNode__Logger.info("Concept %s recall %s"%(cr[1], _r))

            # Calculate F1 score - (P X R)/(P + R)
            _f1 = metrics.f1_score(labels, preds, average=average, labels=labelsList, zero_division=0) # f1
            if isMulticlassLabel:
                _f1 = _f1[cr[2]]
            result[cr[1]]['F1'] = _f1
            if _f1 == 0:
                _DataNode__Logger.warn("Concept %s f1 %s"%(cr[1], _f1))
            else:
                _DataNode__Logger.info("Concept %s f1 %s"%(cr[1], _f1))

        # --- Calculate Total metrics for binary concept
        if isBinary:
            result['Total'] = {}
            tpT = (torch.tensor(tp)).sum()
            result['Total']['TP'] = tpT
            fpT = (torch.tensor(fp)).sum()
            result['Total']['FP'] = fpT
            tnT = (torch.tensor(tn)).sum()
            result['Total']['TN'] = tnT
            fnT = (torch.tensor(fn)).sum()
            result['Total']['FN'] = fnT

            if tpT + fpT:
                pT = tpT / (tpT + fpT)
                result['Total']['P'] = pT
                if pT == 0:
                    _DataNode__Logger.warning("Total precision is %s"%(pT))
                else:
                    _DataNode__Logger.info("Total precision is %s"%(pT))

                rT = tpT / (tpT + fnT)
                result['Total']['R'] = rT
                if rT == 0:
                    _DataNode__Logger.warning("Total recall is %s"%(rT))
                else:
                    _DataNode__Logger.info("Total recall is %s"%(rT))

                if pT + rT:
                    f1T = 2 * pT * rT / (pT + rT)
                    result['Total']['F1'] = f1T
                    if f1T == 0:
                        _DataNode__Logger.warning("Total F1 is %s"%(f1T))
                    else:
                        _DataNode__Logger.info("Total F1 is %s"%(f1T))

                elif tpT + (fpT + fnT)/2:
                    f1T = tpT/(tpT + (fpT + fnT)/2)
                    result['Total']['F1'] = f1T
                    if f1T == 0:
                        _DataNode__Logger.warning("Total F1 is %s"%(f1T))
                    else:
                        _DataNode__Logger.info("Total F1 is %s"%(f1T))
                else:
                    _DataNode__Logger.warning("No able to calculate F1 for Total")
        else:
            result['Total'] = {"No Total metrics for multiclass concept"}

        return result

# Class constructing the data graph based on the sensors data during the model execution
class DataNodeBuilder(dict):
    """
    DataNodeBuilder class that extends Python's built-in dictionary.

    Attributes:
    - context (str): The context in which the DataNodeBuilder is being used, defaults to "build".
    - myLoggerTime: Logger time instance for logging purposes.
    - skeletonDataNode: Data structure for the basic DataNode skeleton.
    - skeletonDataNodeFull: Data structure for the full DataNode skeleton.

    Methods:
    - __init__: Initializes the DataNodeBuilder instance.
    - __getitem__: Overrides dict's __getitem__ to fetch item for a given key.
    - __changToTuple: Converts list elements to tuple form for use as dictionary keys.
    """

    context = "build"

    def __init__(self, *args, **kwargs):
        """
        Initialize the DataNodeBuilder instance.

        Parameters:
        - args: Positional arguments to pass to the dict constructor.
        - kwargs: Keyword arguments to pass to the dict constructor.
            - primaryRootConcept (optional): a Concept or concept name that should
              be preferred when multiple root DataNodes exist. See
              ``setPrimaryRootConcept`` for details.

        Side Effects:
        - Logs the instance creation.
        - Initializes various instance variables.
        """
        # Pull our own kwargs out before handing the rest to dict.__init__,
        # otherwise dict will choke on unknown keyword arguments.
        primaryRootConcept = kwargs.pop("primaryRootConcept", None)

        dict.__init__(self, *args, **kwargs)
        _DataNodeBuilder__Logger.info("")
        _DataNodeBuilder__Logger.info("Called")
        self.myLoggerTime = getRegrTimer_logger()

        from domiknows.utils import getDnSkeletonMode, getDnSkeletonModeFull
        self.skeletonDataNode = getDnSkeletonMode()
        self.skeletonDataNodeFull = getDnSkeletonModeFull()

        dict.__setitem__(self, "DataNodesConcepts", {})
        dict.__setitem__(self, "KeysInOrder", [])

        if args:
            dict.__setitem__(self, "data_item", args[0])

        self.current_dtype = []

        # Optional developer hint for which concept should be treated as the
        # primary root when more than one root DataNode exists. Resolved lazily
        # in ``findRootDataNode`` so that it can be set before or after the
        # DataNodes themselves are built.
        self.primaryRootConcept = primaryRootConcept

    def setPrimaryRootConcept(self, concept):
        """
        Explicitly mark which concept should be treated as the primary root.

        When the builder ends up holding more than one root DataNode (which
        routinely happens because the ``constraint`` concept is added as a
        root, and because some graphs legitimately have several top-level
        concepts), ``getDataNode`` needs to pick one to return. Before this
        hook the choice depended on list ordering, which is not stable.

        Args:
            concept: Either a ``Concept`` instance or its ``name`` (str). Pass
                ``None`` to clear a previously set preference.
        """
        self.primaryRootConcept = concept

    @classmethod
    def clear(cls):
        """Clear DataNodeBuilder class state.
        
        This method resets any class-level state that might persist
        between test runs or other scenarios where clean state is needed.
        """
        # Reset any class-level variables if they exist
        cls.context = "build"
    
    def __contains__(self, key):
        """
        Overloaded __contains__ method for the DataNodeBuilder class.
        This method checks if the key is present in the dictionary-like object,
        filtering out DataNodes with ontology node name "constraint".

        Parameters:
        -----------
        key : any hashable type
            The key to be checked for existence in the dictionary.

        Returns:
        --------
        bool
            True if the key exists and is not filtered out, False otherwise.
        """
        if not dict.__contains__(self, key):
            return False
        
        # If key is 'dataNode', check if any non-constraint DataNodes exist
        if key == 'dataNode':
            existing_dns = dict.__getitem__(self, key)
            if existing_dns:
                # Filter out constraint DataNodes
                filtered_dns = [dn for dn in existing_dns 
                            if dn.getOntologyNode().name != "constraint"]
                return len(filtered_dns) > 0
        
        return True

    def __getitem__(self, key):
        """
        Override dictionary's __getitem__ to fetch item for a given key,
        filtering out DataNodes with ontology node name "constraint".

        Parameters:
        - key: The key to look for in the dictionary.

        Returns:
        The value associated with the provided key, with constraint DataNodes filtered out.
        """
        value = dict.__getitem__(self, key)
        
        # If key is 'dataNode', filter out constraint DataNodes
        if key == 'dataNode' and value:
            filtered_dns = [dn for dn in value 
                        if dn.getOntologyNode().name != "constraint"]
            return filtered_dns
        
        return value

    def __changToTuple(self, v):
        """
        Change elements of value to tuple if they are list, in order to use the value as dictionary keys.

        Parameters:
        - v: The value to be converted.

        Returns:
        The value converted to tuple form if it was a list; otherwise, the original value.
        """
        if isinstance(v, list):
            _v = []
            for v1 in v:
                _v.append(self.__changToTuple(v1))

            return tuple(_v)
        else:
            return v

    def __addVariableNameToSet(self, vName):
        """
        Add a variable name to the internal 'variableSet'.

        This method checks if 'variableSet' exists in the dictionary. If it does not exist,
        it is created. The provided variable name is then added to this set.

        Args:
            vName (str): The variable name to add to the set.
        """
        variableSetName = 'variableSet'
        if not dict.__contains__(self, variableSetName):
            dict.__setitem__(self, variableSetName, set())

        variableSet = dict.__getitem__(self, variableSetName)
        variableSet.add(vName)

    def __addPropertyNameToSet(self, pName):
        """
        Add a property name to the internal 'propertySet'.

        This method checks if 'propertySet' exists in the dictionary. If it does not exist,
        it is created. The provided property name is then added to this set.

        Args:
            pName (str): The property name to add to the set.
        """
        propertySetName = 'propertySet'
        if not dict.__contains__(self, propertySetName):
            dict.__setitem__(self, propertySetName, set())

        propertySet = dict.__getitem__(self, propertySetName)
        propertySet.add(pName)

    def __addSetitemCounter(self):
        """
        Add or increment a global counter for the number of '__setitem__' calls.

        This method checks if a global counter (named 'Counter_setitem') exists in the dictionary.
        If it does not exist, it is created and initialized with 1. If it exists, it is incremented by 1.
        """
        globalCounterName = 'Counter_setitem'
        if not dict.__contains__(self, globalCounterName):
            dict.__setitem__(self, globalCounterName, 1)
        else:
            currentCounter = dict.__getitem__(self, globalCounterName)
            dict.__setitem__(self, globalCounterName, currentCounter + 1)

    def __addSensorCounters(self, skey, value):
        """
        Add or increment a sensor-specific counter for the number of '__setitem__' calls
        with the given sensor key and value.

        This method constructs a unique counter name based on the sensor key ('skey').
        If the counter doesn't exist, it's created and initialized with the given 'value'.
        If the counter already exists, it's incremented.

        A flag named 'recent' is also used to indicate whether the counter was recently incremented.

        Args:
            skey (list): The list of keys representing the sensor. Used to construct the unique counter name.
            value (Any): The value to be counted. If it's a list, it will be converted to a tuple.

        Returns:
            bool: True if the counter for the given '_value' was recently incremented, False otherwise.
        """
        _value = value
        if isinstance(value, list):
            _value = self.__changToTuple(_value)

        counterNanme = 'Counter'
        for s in skey: # skey[2:]:
            counterNanme = counterNanme + '/' + s

        if not dict.__contains__(self, counterNanme):
            try:
                dict.__setitem__(self, counterNanme, {_value : {"counter": 1, "recent" : True}})
            except TypeError:
                return False

            return False
        else:
            currentCounter =  dict.__getitem__(self, counterNanme)

            if _value in currentCounter:
                currentCounter[_value]["counter"] = currentCounter[_value]["counter"] + 1

                if currentCounter[_value]["recent"]:
                    return True
                else:
                    currentCounter[_value]["recent"] = True
                    return False
            else:
                currentCounter[_value]  = {"counter": 1, "recent" : True}

                return False

    def __findConcept(self, conceptName, usedGraph):
        """
        Search for a concept in the graph based on its name.

        Args:
            conceptName (str): The name of the concept to search for.
            usedGraph (Graph object): The graph object where to look for the concept.

        Returns:
            Concept object: The concept object if found, otherwise None.
        """
        # Search in main graph concepts
        if conceptName in usedGraph.concepts:
            return usedGraph.concepts[conceptName]
        
        # Search in subgraph concepts
        for subGraph in usedGraph.subgraphs.values():
            if conceptName in subGraph.concepts:
                return subGraph.concepts[conceptName]
        
        return None

    def __findConceptInfo(self, usedGraph, concept):
        """
        Collects and returns information about a given concept as defined in the graph.

        Args:
            usedGraph (Graph object): The graph object where to look for the concept information.
            concept (Concept object): The concept object for which information is to be collected.

        Returns:
            dict: A dictionary containing various pieces of information about the concept.
                  - 'concept': The concept itself.
                  - 'relation': A boolean indicating whether the concept has any relations.
                  - 'equals': A list of concepts that are equal to the given concept.
                  - 'relationAttrs': A dictionary mapping relation names to their corresponding concept objects.
                  - 'relationAttrsFullName': A dictionary mapping full relation names to their corresponding concept objects.
                  - 'root': A boolean indicating if the concept is a root concept.
                  - 'contains': A list of concepts that this concept contains.
                  - 'containedIn': A list of concepts in which this concept is contained.
        """
        conceptInfo = {
            'name': concept.name,
            'concept': concept,
            'relation': bool(concept.has_a()),
            'equals': concept.get_equal_concepts(),
            'relationAttrs': {rel.name: self.__findConcept(rel.dst.name, usedGraph) for _, rel in enumerate(concept.has_a())},
            'relationAttrsFullName': {rel.fullname: self.__findConcept(rel.dst.name, usedGraph) for _, rel in enumerate(concept.has_a())},
            'root': not ('contains' in concept._in),
            'contains': [contain.dst for contain in concept._out.get('contains', [])],
            'containedIn': [contain.src for contain in concept._in.get('contains', [])]
        }

        return conceptInfo

    def __updateConceptInfo(self,  usedGraph, conceptInfo, sensor):
        """
        Updates concept information based on the given sensor.

        Args:
            usedGraph (Graph object): The graph object where to look for the concept.
            conceptInfo (dict): The existing dictionary containing information about the concept.
            sensor (Sensor object): The sensor object that is being processed.

        Attributes Updated in conceptInfo dictionary:
            - 'relationAttrData': A boolean indicating if the destination attribute is equal to the concept.
            - 'label': A boolean indicating if the sensor has a label attribute and it is set.
            - 'relationName': The name of the relation associated with the sensor.
            - 'relationTypeName': The type name of the relation as a string.
            - 'relationAttrsGraph': Copy of existing 'relationAttrs' if present.
            - 'relationAttrs': A dictionary with updated source and destination attributes.
            - 'relationMode': The mode of the relation.

        Note:
            - This method uses `EdgeSensor` from domiknows.sensor.pytorch.relation_sensors for certain operations.
            - The method updates the 'conceptInfo' dictionary in-place.
        """
        from domiknows.sensor.pytorch.relation_sensors import EdgeSensor
        conceptInfo["relationAttrData"] = False
        conceptInfo['label'] = False
        if hasattr(sensor, 'label') and sensor.label:
            conceptInfo['label'] = True

        if (isinstance(sensor, EdgeSensor)):

            conceptInfo['relationName'] = sensor.relation.name
            conceptInfo['relationTypeName'] = str(type(sensor.relation))

            if 'relationAttrs' in conceptInfo:
                conceptInfo['relationAttrsGraph'] = conceptInfo['relationAttrs']

            conceptInfo['relationAttrs'] = {}

            conceptInfo['relationMode'] = sensor.relation.mode
            conceptInfo['relationAttrs']["src"] = self.__findConcept(sensor.src.name, usedGraph)
            conceptInfo['relationAttrs']["dst"] = self.__findConcept(sensor.dst.name, usedGraph)

            if conceptInfo['relationAttrs']["dst"] == conceptInfo['concept']:
                conceptInfo['relationAttrData'] = True

    def __updateRootDataNodeList(self, *dns):
        """
        Update the list of root dataNodes in the dictionary based on newly added dataNodes and existing ones.

        Args:
            dns (tuple): A tuple containing the dataNodes to be added to the root list. It can contain nested lists.

        Returns:
            None: The function updates the list of root dataNodes in place and doesn't return any value.

        Notes:
            - The function first identifies existing root dataNodes and then updates this list based on the new ones.
            - It uses the `impactLinks` attribute of dataNodes to determine whether a dataNode should be considered a root.
            - If the 'dataNode' key doesn't exist in the dictionary, it will be added.
        """
        if not dns:
            return

        # Get existing roots dataNodes
        if dict.__contains__(self, 'dataNode'):
            dnsRoots = dict.__getitem__(self, 'dataNode')
            _DataNodeBuilder__Logger.debug('Existing elements in the root dataNodes list - %s'%(dnsRoots))
        else:
            dnsRoots = []

        # First flatten the list of new dataNodes
        def flatten(dns):
            for dn in dns:
                if isinstance(dn, list):
                    yield from flatten(dn)
                else:
                    yield dn

        # Flatten the list of new dataNodes
        _flattenDns = list(flatten(dns))
        
        # -- These dnds are filtered out in methods building batches nad providing root databNode
        # remove any dataNodes from flattenDns that do not have relationLinks to any of the existing root dataNodes
        #flattenDns = []
        #for dn in _flattenDns:
        #    if dn.relationLinks:
        #        if any(il in dnsRoots for il in dn.relationLinks):
        #           flattenDns.append(dn)
        #        else:
        #            if dn in dnsRoots:
        #                # remove dn from dnsRoots if present
        #                dnsRoots.remove(dn)
        #    else:
        #        flattenDns.append(dn)

        # Create a set of all unique dataNodes in dnsRoots and flattenDns
        allDns = set(dnsRoots)
        allDns.update(_flattenDns)

        # -- Update list of existing root dataNotes

        # Will be used to store datanotes with no incoming links
        noIncomingDNs = []

        # Count the number of incoming links for each dataNode
        incomingLinks = {dn: 0 for dn in allDns}
        dnTypes = {}
        for dn in allDns:
            if dn.ontologyNode in dnTypes:
                dnTypes[dn.ontologyNode].append(dn)
            else:
                dnTypes[dn.ontologyNode] = [dn]

            incomingLinks[dn] = len(dn.impactLinks)

        # Find the root dataNodes which have no incoming links
        noIncomingDNs = [dn for dn in allDns if (incomingLinks[dn] == 0 or not dn.impactLinks)]
        noIncomingDNs = sorted(noIncomingDNs, key=lambda dn: len(dnTypes[dn.ontologyNode]), reverse=False)

        newDnsRoots = noIncomingDNs
        
        # Remove any dataNodes from dnsRoots that are not in newDnsRoots
        dnsRoots = [dn for dn in dnsRoots if dn in newDnsRoots]

        # if newDnsRoots is empty
        if not newDnsRoots:
            newDnsRoots = list(allDns)
            newDnsRoots = sorted(newDnsRoots, key=lambda dn: len(dnTypes[dn.ontologyNode]), reverse=False)

        # Set the updated root list
        if not getProductionModeStatus():
            _DataNodeBuilder__Logger.info('Updated elements in the root dataNodes list - %s'%(newDnsRoots))

        # The `constraint` concept is injected as a root by the graph machinery
        # but must never be *the* root we return. Previously we only rotated
        # when it happened to land at index 0, which left the result dependent
        # on the (unstable) input ordering. Instead, partition deterministically:
        # real concepts first (sorted by rarity, name, instanceID), constraint
        # DataNodes pushed to the tail so they remain accessible but out of the
        # way.
        if newDnsRoots:
            def _root_sort_key(dn):
                return (
                    len(dnTypes[dn.ontologyNode]),
                    dn.ontologyNode.name,
                    dn.instanceID,
                )

            regularRoots = [dn for dn in newDnsRoots if dn.ontologyNode.name != 'constraint']
            constraintRoots = [dn for dn in newDnsRoots if dn.ontologyNode.name == 'constraint']
            regularRoots.sort(key=_root_sort_key)
            constraintRoots.sort(key=_root_sort_key)
            newDnsRoots = regularRoots + constraintRoots

        dict.__setitem__(self, 'dataNode', newDnsRoots) # Updated the dict

        return
    
    def __buildRelationLink(self, vInfo, conceptInfo, keyDataName):
        """
        Build or update relation dataNode in the data graph for a given key.

        Args:
            vInfo (object): Holds information about the value (e.g., tensor details).
            conceptInfo (dict): Information about the concept the dataNode represents.
            keyDataName (str): The key name for the attribute in question.

        Returns:
            None: The method updates the data graph in-place.
        """
        relationName = conceptInfo['concept'].name

        # Check if data graph started
        existingRootDns = dict.__getitem__(self, 'dataNode') # DataNodes roots

        if not existingRootDns:
            _DataNodeBuilder__Logger.error('No dataNode created yet - abandon processing relation link dataNode value for %s and attribute %s'%(relationName,keyDataName))
            return # No graph yet - information about relation should not be provided yet

        # Find if DataNodes for this relation have been created
        existingDnsForRelation = self.findDataNodesInBuilder(select = relationName)

        existingDnsForRelationNotSorted = OrderedDict()
        for dn in existingDnsForRelation:
            existingDnsForRelationNotSorted[dn.getInstanceID()] = dn

        existingDnsForRelationSorted = OrderedDict(sorted(existingDnsForRelationNotSorted.items()))

        # This is an information about relation attributes
        if conceptInfo['relationAttrData']:
            if '.' in keyDataName:
                index = keyDataName.index('.')
                attrName = keyDataName[0:index]
            else:
                attrName = keyDataName
            
            path_parts = attrName.split('/')
            if path_parts and path_parts[-1]:
                attrName = path_parts[-1]

            relationAttrsCacheName = conceptInfo['concept'].name + "RelationAttrsCache"

            if not dict.__contains__(self, relationAttrsCacheName):
                dict.__setitem__(self, relationAttrsCacheName, {})

            relationAttrsCache =  dict.__getitem__(self, relationAttrsCacheName)
            relationAttrsCache[attrName] = vInfo.value

            if not getProductionModeStatus():
                _DataNodeBuilder__Logger.info('Caching received data for %s related to relation %s dataNode, found %i existing dataNode of this type - provided value has length %i'
                                         %(keyDataName,relationName,len(existingDnsForRelation),vInfo.len))

            # Find if all the needed attribute were initialized
            allAttrInit = True
            for relationAttributeName, _ in conceptInfo['relationAttrsGraph'].items():
                if relationAttributeName not in relationAttrsCache:
                    allAttrInit = False
                    break

            if allAttrInit: #Create links for the relation DataNode
                # Find DataNodes connected by this relation based on graph definition
                existingDnsForAttr = OrderedDict() # DataNodes for Attributes of the relation
                for relationAttributeName, relationAttributeConcept in conceptInfo['relationAttrsGraph'].items():
                    _existingDnsForAttr = self.findDataNodesInBuilder(select = relationAttributeConcept.name)

                    if _existingDnsForAttr:
                        existingDnsForAttr[relationAttributeName] = _existingDnsForAttr
                        if not getProductionModeStatus():
                            _DataNodeBuilder__Logger.info('Found %i dataNodes of the attribute %s for concept %s'%(len(_existingDnsForAttr),relationAttributeName,relationAttributeConcept.name))
                    else:
                        existingDnsForAttr[relationAttributeName] = []
                        _DataNodeBuilder__Logger.warning('Not found dataNodes of the attribute %s for concept %s'%(relationAttributeName,relationAttributeConcept.name))

                attributeNames = [*existingDnsForAttr]

                # Create links between this relation and instance dataNode based on the candidate information provided by sensor for each relation attribute
                for relationDnIndex, relationDn in existingDnsForRelationSorted.items():    
                    for attributeIndex, attribute in enumerate(attributeNames):
                        candidatesForRelation = relationAttrsCache[attribute][relationDnIndex]

                        for candidateIndex, candidate in enumerate(candidatesForRelation):
                            isInRelation = candidate.item()
                            if isInRelation == 0:
                                continue

                            if attribute not in existingDnsForAttr:
                                _DataNodeBuilder__Logger.error('Attribute %s not found in existing dataNodes for relation %s'%(attribute,relationName))
                                continue
                            if candidateIndex >= len(existingDnsForAttr[attribute]):
                                _DataNodeBuilder__Logger.error('Candidate index %i is out of range for existing dataNodes of attribute %s for relation %s'%(candidateIndex,attribute,relationName))
                                continue
                            candidateDn = existingDnsForAttr[attribute][candidateIndex]

                            #if attributeIndex == 0:
                            #   candidateDn.addRelationLink(attribute, relationDn)

                            relationDn.addRelationLink(attribute, candidateDn)
                            if (not self.skeletonDataNode):
                                relationDn.attributes[keyDataName] = vInfo.value[relationDnIndex] # Add / /Update value of the attribute

                if not getProductionModeStatus():
                    _DataNodeBuilder__Logger.info('Create links between the relation %s and instance dataNode of types'%(conceptInfo['concept'].name))
            else:
                # Just add the sensor value to relation DataNodes
                if not getProductionModeStatus():
                    if keyDataName in self:
                        _DataNodeBuilder__Logger.info('Updating attribute %s in relation link dataNodes %s'%(keyDataName,conceptInfo['concept'].name))
                    else:
                        _DataNodeBuilder__Logger.info('Adding attribute %s to relation link dataNodes %s'%(keyDataName,conceptInfo['concept'].name))

                if (not self.skeletonDataNode):
                    for i, rDn in existingDnsForRelationSorted.items(): # Loop through all relation links dataNodes
                        rDn.attributes[keyDataName] = vInfo.value[i] # Add / /Update value of the attribute

            self.__updateRootDataNodeList(list(existingDnsForRelationSorted.values()))
        else:
            # -- DataNode with this relation already created  - update it with new attribute value
            if not getProductionModeStatus():
                if keyDataName in self:
                    _DataNodeBuilder__Logger.info('Updating attribute %s in relation link dataNodes %s'%(keyDataName,conceptInfo['concept'].name))
                else:
                    _DataNodeBuilder__Logger.info('Adding attribute %s to relation link dataNodes %s'%(keyDataName,conceptInfo['concept'].name))

            if len(existingDnsForRelation) != vInfo.len:
                error_msg = (
                    'Relation update length mismatch for relation %s and key %s: '
                    'existing relation datanodes=%i, provided tensor length=%i'
                    % (relationName, keyDataName, len(existingDnsForRelation), vInfo.len)
                )
                _DataNodeBuilder__Logger.error(error_msg)
                raise ValueError(error_msg)

            if (not self.skeletonDataNode):
                if len(existingDnsForRelationSorted) == 1:
                    if vInfo.dim == 0:
                        existingDnsForRelationSorted[0].attributes[keyDataName] = vInfo.value # Add / /Update value of the attribute
                elif vInfo.dim > 0:
                    for i, rDn in existingDnsForRelationSorted.items(): # Loop through all relations links dataNodes
                        rDn.attributes[keyDataName] = vInfo.value[i] # Add / /Update value of the attribute
                else:
                    pass

    def __createInitialDataNode(self, vInfo, conceptInfo, keyDataName):
        """
        Create initial data nodes for the data graph.

        Args:
            vInfo (object): Contains information about the value, like its length.
            conceptInfo (dict): Information about the concept associated with the data node.
            keyDataName (str): The name of the key for which the data node is being created.

        Returns:
            list: A list of created DataNode objects.
        """
        conceptName = conceptInfo['concept'].name

        dns = []

        if not getProductionModeStatus():
            _DataNodeBuilder__Logger.info('Creating initial dataNode - provided value has length %i'%(vInfo.len))

        if vInfo.len == 1: # Will use "READER" key as an id of the root dataNode
            instanceValue = ""

            if "READER" in self:
                instanceID = dict.__getitem__(self, "READER")
            else:
                instanceID = 0

            initialDn = DataNode(myBuilder = self, instanceID = instanceID, instanceValue = instanceValue, ontologyNode = conceptInfo['concept'])

            if (not self.skeletonDataNode):
                initialDn.attributes[keyDataName] = vInfo.value

            if not getProductionModeStatus():
                _DataNodeBuilder__Logger.info('Created single dataNode with id %s of type %s'%(instanceID,conceptName))
            dns.append(initialDn)
        elif vInfo.len > 1:
            for vIndex, v in enumerate(vInfo.value):
                instanceValue = ""
                instanceID = vIndex
                newInitialDn = DataNode(myBuilder = self, instanceID = instanceID, instanceValue = instanceValue, ontologyNode = conceptInfo['concept'])

                if (not self.skeletonDataNode):
                    newInitialDn.attributes[keyDataName] = v

                dns.append(newInitialDn)

            if not getProductionModeStatus():
                _DataNodeBuilder__Logger.info('Created %i dataNodes of type %s'%(len(dns),conceptName))

        self.__updateRootDataNodeList(dns)

        return dns

    def __createSingleDataNode(self, vInfo, conceptInfo, keyDataName):
        """
        Create initial data nodes for the data graph.

        Args:
            vInfo (object): Contains information about the value, like its length.
            conceptInfo (dict): Information about the concept associated with the data node.
            keyDataName (str): The name of the key for which the data node is being created.

        Returns:
            list: A list of created DataNode objects.
        """
        conceptName = conceptInfo['concept'].name
        if not getProductionModeStatus():
            _DataNodeBuilder__Logger.info('Received information about dataNodes of type %s - value dim is %i and length is %i'%(conceptName,vInfo.dim,vInfo.len))

        # -- Create a single the new dataNode
        instanceValue = ""
        instanceID = 0
        newSingleDn = DataNode(myBuilder = self, instanceID = instanceID, instanceValue = instanceValue, ontologyNode = conceptInfo['concept'])
        if (not self.skeletonDataNode):
            newSingleDn.attributes[keyDataName] = vInfo.value

        if not getProductionModeStatus():
            _DataNodeBuilder__Logger.info('Single new dataNode %s created'%(newSingleDn))

        self.__updateRootDataNodeList(newSingleDn)

        return [newSingleDn]

    def __createMultiplyDataNode(self, vInfo, conceptInfo, keyDataName):
        """
        Create multiple data nodes based on various conditions.

        Args:
            vInfo (object): Information about the value, like its dimension and length.
            conceptInfo (dict): Information about the concept associated with the data nodes.
            keyDataName (str): The name of the key for which the data node is being created.

        Returns:
            list: A list of the created DataNode objects.
        """
        conceptName = conceptInfo['concept'].name

        # Master List of lists of created dataNodes - each list in the master list represent set of new dataNodes connected to the same parent dataNode
        # (identified by the index in the master list)
        dns = []

        if not getProductionModeStatus():
            _DataNodeBuilder__Logger.info('Received information about dataNodes of type %s - value dim is %i and length is %i'%(conceptName,vInfo.dim,vInfo.len))

        # --- Create dataNodes

        # Check the type of sensor data
        if vInfo.dim == 0:
            _DataNodeBuilder__Logger.warning('Provided value is empty %s - abandon the update'%(vInfo.value))
            return
        elif vInfo.dim == 1: # List with indexes for new DataNodes and data for attribute
            if not getProductionModeStatus():
                _DataNodeBuilder__Logger.info('Adding %i new dataNodes of type %s'%(vInfo.len,conceptName))

            for vIndex, v in enumerate(vInfo.value):
                instanceValue = ""
                instanceID = vIndex

                # Create new DataNode
                newDn = DataNode(myBuilder = self, instanceID = instanceID, instanceValue = instanceValue, ontologyNode = conceptInfo['concept'])

                # add attribute
                if (not self.skeletonDataNode):
                    newDn.attributes[keyDataName] = v

                dns.append(newDn)
        elif vInfo.dim == 2: # Two dimensional relation information
            if "relationMode" in conceptInfo:
                relatedDnsType = conceptInfo["relationAttrs"]['src']
                relatedDns = self.findDataNodesInBuilder(select = relatedDnsType)

                if len(vInfo.value) > 0:
                    try:
                        requiredLenOFRelatedDns = len(vInfo.value[0])
                    except IndexError:
                        requiredLenOFRelatedDns = 0
                else:
                    requiredLenOFRelatedDns = 0

                if requiredLenOFRelatedDns != len(relatedDns):
                    _DataNodeBuilder__Logger.warning('Value of %s expects %i related dataNode of type %s but the number of existing dataNodes is %i - abandon the update'
                                                    %(conceptInfo['relationName'],requiredLenOFRelatedDns,relatedDnsType,len(relatedDns)))
                    return

                if not getProductionModeStatus():
                    _DataNodeBuilder__Logger.info('Create %i new dataNodes of type %s'%(vInfo.len,conceptName))

                    if not conceptInfo['relation']:
                        _DataNodeBuilder__Logger.info('It is a contain update of type - %s'%(conceptInfo["relationMode"]))
                        if conceptInfo["relationMode"] == "forward":
                            _DataNodeBuilder__Logger.info('%s is contain in %s'%(conceptName, relatedDnsType))
                        else:
                            _DataNodeBuilder__Logger.info('%s is contain in %s'%(relatedDnsType, conceptName))

                for i in range(0,vInfo.len):
                    instanceValue = ""
                    instanceID = i
                    newDn = DataNode(myBuilder = self, instanceID = instanceID, instanceValue = instanceValue, ontologyNode = conceptInfo['concept'])

                    if (not self.skeletonDataNode):
                        newDn.attributes[keyDataName] = vInfo.value[i]
                    dns.append(newDn)

                    # If it is not a regular relation but (Create contain relation between the new DataNode and existing DataNodes
                    if not conceptInfo['relation']:
                        if conceptInfo["relationMode"] == "forward":
                            for index, isRelated in enumerate(vInfo.value[i]):
                                if isRelated == 1:
                                    relatedDns[index].addChildDataNode(newDn)
                        elif conceptInfo["relationMode"] == "backward":
                            for index, isRelated in enumerate(vInfo.value[i]):
                                if isRelated == 1:
                                    newDn.addChildDataNode(relatedDns[index])
            else:
                if not getProductionModeStatus():
                    _DataNodeBuilder__Logger.info('Create %i new dataNodes of type %s'%(vInfo.len,conceptName))
                for i in range(0,vInfo.len):
                    instanceValue = ""
                    instanceID = i
                    newDn = DataNode(myBuilder = self, instanceID = instanceID, instanceValue = instanceValue, ontologyNode = conceptInfo['concept'])

                    dns.append(newDn)
        else:
            _DataNodeBuilder__Logger.warning('It is an unsupported sensor input - %s'%(vInfo))

        self.__updateRootDataNodeList(dns)
        return dns

    def __updateDataNodes(self, vInfo, conceptInfo, keyDataName):
        """
        Update existing data nodes based on various conditions.

        Notes:
        - This function is not called when `skeletonDataNode` is on.

        Args:
            vInfo (object): Information about the value, like its dimension and length.
            conceptInfo (dict): Information about the concept associated with the data nodes.
            keyDataName (str): The name of the key for which the data node is being updated.

        """
        # print(keyDataName)
        conceptName = conceptInfo['concept'].name
        existingDnsForConcept = self.findDataNodesInBuilder(select = conceptName) # Try to get DataNodes of the current concept

        if not existingDnsForConcept:
            return

        if not getProductionModeStatus():
            if keyDataName in existingDnsForConcept[0].attributes:
                _DataNodeBuilder__Logger.info('Updating attribute %s in existing dataNodes - found %i dataNodes of type %s'%(keyDataName, len(existingDnsForConcept),conceptName))
            else:
                _DataNodeBuilder__Logger.info('Adding attribute %s in existing dataNodes - found %i dataNodes of type %s'%(keyDataName, len(existingDnsForConcept),conceptName))

        if len(existingDnsForConcept) > vInfo.len: # Not enough elements in the value
            _DataNodeBuilder__Logger.warning('Provided value has length %i but found %i existing dataNode - abandon the update'%(vInfo.len,len(existingDnsForConcept)))
        elif len(existingDnsForConcept) == vInfo.len: # Number of  value elements matches the number of found dataNodes
            if len(existingDnsForConcept) == 0:
                return
            elif vInfo.dim == 0:
                if isinstance(vInfo.value, torch.Tensor):
                    if keyDataName[0] == '<' and keyDataName[-1] == '>':
                        existingDnsForConcept[0].attributes[keyDataName] = [1-vInfo.value.item(), vInfo.value.item()]
                    else:
                        existingDnsForConcept[0].attributes[keyDataName] = vInfo.value
                else:
                    existingDnsForConcept[0].attributes[keyDataName] = [vInfo.value]
            else:
                for vIndex, v in enumerate(vInfo.value):
                    if isinstance(existingDnsForConcept[vIndex], DataNode): # Check if DataNode
                        existingDnsForConcept[vIndex].attributes[keyDataName] = v
                    else:
                        _DataNodeBuilder__Logger.error('Element %i in the list is not a dataNode - skipping it'%(vIndex))
                        raise ValueError('Element %i in the list is not a dataNode - skipping it'%(vIndex))

                if keyDataName[0] == '<' and keyDataName[-1] == '>':
                    if "contains" in existingDnsForConcept[0].impactLinks:
                        dnParent = existingDnsForConcept[0].impactLinks["contains"][0]
                        dnParent.attributes[keyDataName] = vInfo.value
        elif len(existingDnsForConcept) < vInfo.len: # Too many elements in the value
            _DataNodeBuilder__Logger.warning('Provided value has length %i but found %i existing dataNode - abandon the update'%(vInfo.len,len(existingDnsForConcept)))

        # Check if this is the contain relation update or attribute update
        if "relationMode" in conceptInfo and  not conceptInfo["relation"]:
            relatedDnsType = conceptInfo["relationAttrs"]['src']

            relatedDns = self.findDataNodesInBuilder(select = relatedDnsType)
            
            if len(relatedDns) == 0:
                equalConcept = relatedDnsType.get_equal_concepts()
                if equalConcept:
                    relatedDns = self.findDataNodesInBuilder(select = equalConcept[0].name)

            if vInfo.dim:
                requiredLenOFRelatedDns = len(vInfo.value[0])
            else:
                requiredLenOFRelatedDns = len(vInfo.item())

            if requiredLenOFRelatedDns != len(relatedDns):
                _DataNodeBuilder__Logger.error('Provided value expected %i related dataNode of type %s but the number of existing dataNodes is %i - abandon the update'
                                              %(requiredLenOFRelatedDns,relatedDnsType,len(relatedDns)))
                raise ValueError('Provided value expected %i related dataNode of type %s but the number of existing dataNodes is %i - abandon the update'
                                              %(requiredLenOFRelatedDns,relatedDnsType,len(relatedDns)))


            if not getProductionModeStatus():
                _DataNodeBuilder__Logger.info('It is a contain update of type - %s'%(conceptInfo["relationMode"]))
                if conceptInfo["relationMode"] == "forward":
                    _DataNodeBuilder__Logger.info('%s is contain in %s'%(conceptName, relatedDnsType))
                else:
                    _DataNodeBuilder__Logger.info('%s is contain in %s'%(relatedDnsType, conceptName))

            for i in range(0,vInfo.len):
                exitingDn = existingDnsForConcept[i]

                if conceptInfo["relationMode"] == "forward":
                    for index, isRelated in enumerate(vInfo.value[i]):
                        if isRelated == 1:
                            relatedDns[index].addChildDataNode(exitingDn)
                elif conceptInfo["relationMode"] == "backward":
                    for index, isRelated in enumerate(vInfo.value[i]):
                        if isRelated == 1:
                            exitingDn.addChildDataNode(relatedDns[index])

            self.__updateRootDataNodeList(existingDnsForConcept)

    def __buildDataNode(self, vInfo, conceptInfo, keyDataName):
        """
        Build or update a data node in the data graph for a given relationAttributeConcept.

        Notes:
            - This function will either create initial data nodes, create single data nodes,
              create multiple data nodes, or update existing data nodes based on various conditions.

        Args:
            vInfo (object): Information about the value, like its dimension and length.
            conceptInfo (dict): Information about the concept associated with the data nodes.
            keyDataName (str): The name of the key for which the data node is being updated or created.

        Returns:
            object: Newly created or updated data nodes.
        """
        conceptName = conceptInfo['concept'].name

        if not dict.__contains__(self, 'dataNode'):   # ------ No DataNode yet
            return self.__createInitialDataNode(vInfo, conceptInfo, keyDataName) # Done - End the method
        else:
            # ---------- DataNodes already created
            existingDnsForConcept = self.findDataNodesInBuilder(select = conceptName) # Try to get DataNodes of the current concept

            if len(existingDnsForConcept) == 0:# Check if DataNode for this concept already created
                # No DataNode of this concept created yet

                # If attribute value is a single element - will create a single new DataNode
                if vInfo.len == 1 and vInfo.dim < 2:
                    return self.__createSingleDataNode(vInfo, conceptInfo, keyDataName)
                else: # -- Value is multiple elements
                    return self.__createMultiplyDataNode(vInfo, conceptInfo, keyDataName)
            else: # DataNode with this concept already created - update it
                if (not self.skeletonDataNode):
                    self.__updateDataNodes(vInfo, conceptInfo, keyDataName)

    def __addEquality(self, vInfo, conceptInfo, equalityConceptName, keyDataName):
        """
        Add equality relations between existing data nodes of specified concepts based on the provided value information.

        Args:
            vInfo (object): Information about the value matrix that indicates equality, like its shape.
            conceptInfo (dict): Information about the concept associated with one set of data nodes.
            equalityConceptName (str): The name of the second concept associated with another set of data nodes.
            keyDataName (str): The name of the key for which the data node is being checked for equality.

        Notes:
            - Logging statements are used to indicate the progress and success of the equality addition.
            - Checks are made to ensure that data nodes exist for both specified concepts before proceeding.
            - The function uses the instance IDs of the data nodes and the shape of `vInfo.value` to establish the equality.
        """
        conceptName = conceptInfo['concept'].name
        existingDnsForConcept = self.findDataNodesInBuilder(select = conceptName)
        existingDnsForEqualityConcept = self.findDataNodesInBuilder(select = equalityConceptName)

        if not existingDnsForConcept and not existingDnsForEqualityConcept:
            _DataNodeBuilder__Logger.warning('No datNodes created for concept %s and equality concept %s'%(conceptName,equalityConceptName))
            return

        if not existingDnsForConcept:
            _DataNodeBuilder__Logger.warning('No datNodes created for concept %s'%(conceptName))
            return

        if not existingDnsForEqualityConcept:
            _DataNodeBuilder__Logger.warning('No datNodes created for equality concept %s'%(equalityConceptName))
            return

        if not getProductionModeStatus():
            _DataNodeBuilder__Logger.info('Added equality between dataNodes of types %s and %s'%(conceptName,equalityConceptName))

        for conceptDn in existingDnsForConcept:
            for equalDn in existingDnsForEqualityConcept:

                if conceptDn.getInstanceID() >= vInfo.value.shape[0]:
                    continue

                if equalDn.getInstanceID() >= vInfo.value.shape[1]:
                    continue

                if vInfo.value[conceptDn.getInstanceID(), equalDn.getInstanceID()]:
                    if not getProductionModeStatus():
                        _DataNodeBuilder__Logger.info('DataNodes of %s is equal to %s'%(conceptDn,equalDn))
                    conceptDn.addEqualTo(equalDn)

    def __processAttributeValue(self, value, keyDataName):
        """
        Processes the attribute value to determine its structure and nature.

        This method analyzes the attribute value and categorizes it based on its dimensionality,
        whether it is a scalar or a list, and its length. It returns a named tuple with this
        information, which can be used for further processing or logging.

        Args:
            value (Union[torch.Tensor, list, scalar]): The value of the attribute to be processed.
            keyDataName (str): The name of the attribute for which the value is processed.

        Returns:
            namedtuple: A named tuple 'ValueInfo' with fields 'len', 'value', and 'dim' where
                - 'len' is the length of the first dimension of the value.
                - 'value' is the original or processed value.
                - 'dim' is the number of dimensions of the value.

        Notes:
            - Tensor or list with a length of 1 is considered as scalar.
            - It supports Tensor, list, and scalar data types.
        """
        ValueInfo = namedtuple('ValueInfo', ["len", "value", 'dim'])

        if isinstance(value, torch.Tensor):
            dimV = value.dim()
            if dimV:
                lenV = len(value)
            else:
                lenV = 1
        else:
            lenV = len(value)

        if not isinstance(value, (torch.Tensor, list)): # It is scalar value
            return ValueInfo(len = 1, value = value, dim=0)

        if isinstance(value, torch.Tensor) and dimV == 0: # It is a Tensor but also scalar value
            return ValueInfo(len = 1, value = value.item(), dim=0)

        # Executable multi-answer labels are intentionally wrapped as [1, N]
        # so the builder creates one constraint DataNode while retaining the
        # N-position vector as that node's label value.
        if (
            keyDataName.startswith('ELC')
            and keyDataName.endswith('/label')
            and isinstance(value, torch.Tensor)
            and dimV >= 2
            and lenV == 1
        ):
            return ValueInfo(len=1, value=value.squeeze(0), dim=0)

        if (lenV == 1): # It is Tensor or list with length 1 - treat it as scalar
            if isinstance(value, list) and not isinstance(value[0], (torch.Tensor, list)) : # Unpack the value
                return ValueInfo(len = 1, value = value[0], dim=0)
            elif isinstance(value, torch.Tensor) and dimV < 2:
                return ValueInfo(len = 1, value = torch.squeeze(value, 0), dim=0)

        #  If it is Tensor or list with length 2 but it is for attribute providing probabilities - assume it is a scalar value
        if isinstance(value, list) and lenV ==  2 and keyDataName[0] == '<':
            return ValueInfo(len = 1, value = value, dim=0)
        elif isinstance(value, torch.Tensor) and lenV ==  2 and dimV  == 0 and keyDataName[0] == '<':
            return ValueInfo(len = 1, value = value, dim=0)

        if isinstance(value, list):
            if not isinstance(value[0], (torch.Tensor, list)) or (isinstance(value[0], torch.Tensor) and value[0].dim() == 0):
                return ValueInfo(len = lenV, value = value, dim=1)
            elif not isinstance(value[0][0], (torch.Tensor, list)) or (isinstance(value[0][0], torch.Tensor) and value[0][0].dim() == 0):
                return ValueInfo(len = lenV, value = value, dim=2)
            elif not isinstance(value[0][0][0], (torch.Tensor, list)) or (isinstance(value[0][0][0], torch.Tensor) and value[0][0][0].dim() == 0):
                return ValueInfo(len = lenV, value = value, dim=3)
            else:
                _DataNodeBuilder__Logger.warning('Dimension of nested list value for key %s is more then 3 returning dimension 4'%(keyDataName))
                return ValueInfo(len = lenV, value = value, dim=4)

        elif isinstance(value, torch.Tensor):
            return ValueInfo(len = lenV, value = value, dim=dimV)

    def collectTime(self, start):
        """
        Collects the time taken for the __setitem__ operation and stores it in internal lists.

        This method calculates the time elapsed for a __setitem__ operation and appends that,
        along with the start and end timestamps, to respective lists stored in the object.

        Args:
            start (int): The start time of the __setitem__ operation in nanoseconds.

        Notes:
            - The time taken for each __setitem__ operation is stored in a list named 'DataNodeTime'.
            - The start time for each __setitem__ operation is stored in a list named 'DataNodeTime_start'.
            - The end time for each __setitem__ operation is stored in a list named 'DataNodeTime_end'.
        """
        # Collect time used for __setitem__
        end = perf_counter_ns()
        currentTime =  end - start

        timeList = self.setdefault("DataNodeTime", [])
        timeList.append(currentTime)
        startTimeList = self.setdefault("DataNodeTime_start", [])
        startTimeList.append(start)
        endTimeList = self.setdefault("DataNodeTime_end", [])
        endTimeList.append(end)

    def __setitem__(self, _key, value):
        """
        Overloaded __setitem__ method for the DataNodeBuilder class.
        This method is responsible for adding or updating key-value pairs in the dictionary-like object.

        Parameters:
        -----------
        _key : Sensor, Property, Concept, or str
            The key to insert into the dictionary. It can be an instance of Sensor, Property, Concept classes, or a string.
        value : any
            The value to associate with the key. It can be of any data type.

        Behavior:
        ---------
        - If `_key` is a Sensor and its `build` attribute is set to False, the value is directly inserted without further processing.
        - If `_key` is a Property, the value is directly inserted without further processing.
        - If `_key` is a Concept or a string containing a Concept, additional logic is invoked to update the associated graph and indices.
        - If the system is not in production mode, additional logging and checks are performed.

        Returns:
        --------
        None

        Side Effects:
        -------------
        - Updates the underlying dictionary.
        - May update an associated graph.
        - Logs messages to _DataNodeBuilder__Logger.
        - Updates the DataNode's timing metrics.
        """
        from ..sensor import Sensor

        start = perf_counter_ns()
        self.__addSetitemCounter()

        if isinstance(_key, (Sensor, Property, Concept)):
            key = _key.fullname
            if  isinstance(_key, Sensor) and not _key.build:
                if isinstance(value, torch.Tensor):
                    _DataNodeBuilder__Logger.debug('No processing (because build is set to False) - key - %s, key type - %s, value - %s, shape %s'%(key,type(_key),type(value),value.shape))
                elif isinstance(value, list):
                    _DataNodeBuilder__Logger.debug('No processing (because build is set to False) - key - %s, key type - %s, value - %s, length %s'%(key,type(_key),type(value),len(value)))
                else:
                    _DataNodeBuilder__Logger.debug('No processing (because build is set to False) - key - %s, key type - %s, value - %s'%(key,type(_key),type(value)))

                self.collectTime(start)
                return dict.__setitem__(self, _key, value)

            if  isinstance(_key, Property):
                if isinstance(value, torch.Tensor):
                    _DataNodeBuilder__Logger.debug('No processing Property as key - key - %s, key type - %s, value - %s, shape %s'%(key,type(_key),type(value),value.shape))
                elif isinstance(value, list):
                    _DataNodeBuilder__Logger.debug('No processing Property as key - key - %s, key type - %s, value - %s, length %s'%(key,type(_key),type(value),len(value)))
                else:
                    _DataNodeBuilder__Logger.debug('No processing Property as key - key - %s, key type - %s, value - %s'%(key,type(_key),type(value)))

                self.collectTime(start)
                return dict.__setitem__(self, _key, value)
        elif isinstance(_key, str):
            key = _key
        else:
            _DataNodeBuilder__Logger.error('key - %s, type %s is not supported'%(_key,type(_key)))
            self.collectTime(start)
            return

        skey = key.split('/')

        # Check if the key with this value has been set recently
        # If not create a new sensor for it
        # If yes stop __setitem__ and return - the same value for the key was added last time that key was set
        if not getProductionModeStatus() and self.__addSensorCounters(skey, value):
            self.myLoggerTime.info(f"DataNode Builder skipping repeated value for sensor  - {skey}")
            self.collectTime(start)
            return # Stop __setitem__ for repeated key value combination

        if not getProductionModeStatus():
            if isinstance(value, torch.Tensor):
                _DataNodeBuilder__Logger.info('key - %s, key type - %s, value - %s, shape %s'%(key,type(_key),type(value),value.shape))
            elif isinstance(value, list):
                _DataNodeBuilder__Logger.info('key - %s, key type - %s, value - %s, length %s'%(key,type(_key),type(value),len(value)))
            else:
                _DataNodeBuilder__Logger.info('key - %s, key type - %s, value - %s'%(key,type(_key),type(value)))

        if value is None:
            _DataNodeBuilder__Logger.error('The value for the key %s is None - abandon the update'%(key))
            self.collectTime(start)
            return dict.__setitem__(self, _key, value)

        # Store dtype if value is a torch tensor
        if isinstance(value, torch.Tensor):
            self.current_dtype.append(value.dtype)

        if len(skey) < 2:
            _DataNodeBuilder__Logger.error('The key %s has only two elements, needs at least three - abandon the update'%(key))
            self.collectTime(start)
            return dict.__setitem__(self, _key, value)

        usedGraph = dict.__getitem__(self, "graph")

        # Find if the key include concept from graph

        graphPathIndex = usedGraph.cutGraphName(skey)
        keyWithoutGraphName = skey[graphPathIndex:]
        graphPath =  ''.join(map(str, skey[:graphPathIndex]))

        # Check if found concept in the key
        if not keyWithoutGraphName:
            _DataNodeBuilder__Logger.warning('key - %s has not concept part - returning'%(key))
            self.collectTime(start)
            return dict.__setitem__(self, _key, value)

        # Find description of the concept in the graph
        if isinstance(_key, Sensor):
            try:
                conceptName = _key.concept.name
            except TypeError as _:
                conceptName = keyWithoutGraphName[0]
        else:
            conceptName = keyWithoutGraphName[0]
        concept = self.__findConcept(conceptName, usedGraph)

        if not concept:
            _DataNodeBuilder__Logger.warning('conceptName - %s has not been found in the used graph %s - returning'%(conceptName,usedGraph.fullname))
            self.collectTime(start)
            return dict.__setitem__(self, _key, value)

        conceptInfo = self.__findConceptInfo(usedGraph, concept)

        if isinstance(_key, Sensor):
            self.__updateConceptInfo(usedGraph, conceptInfo, _key)

        DataNodesConcepts = dict.__getitem__(self, "DataNodesConcepts")
        # Only build the datanode if it is not a full skeleton mode or if the first initial datanode has not been created yet
        if not self.skeletonDataNodeFull or ("dataNode" not in self):
            # Only build the datanode if it is not a skeleton mode or if the datanodes for the given concept have not been created yet
            # or if the concept is a relation
            if (not self.skeletonDataNode) or (conceptName not in DataNodesConcepts) or ("relationName" in conceptInfo):
                # Create key for DataNode construction
                keyDataName = "".join(map(lambda x: '/' + x, keyWithoutGraphName[1:-1]))
                keyDataName = keyDataName[1:] # __cut first '/' from the string

                if conceptInfo['label']:
                    keyDataName += '/label'

                vInfo = self.__processAttributeValue(value, keyDataName)

                # Decide if this is equality between concept data, dataNode creation or update for concept or relation link
                if keyDataName.find("_Equality_") > 0:
                    equalityConceptName = keyDataName[keyDataName.find("_Equality_") + len("_Equality_"):]
                    self.__addEquality(vInfo, conceptInfo, equalityConceptName, keyDataName)
                else:
                    _DataNodeBuilder__Logger.debug('%s found in the graph; it is a concept'%(conceptName))
                    index = self.__buildDataNode(vInfo, conceptInfo, keyDataName)   # Build or update Data node

                    if index:
                        indexKey = graphPath  + '/' + conceptName + '/index'
                        dict.__setitem__(self, indexKey, index)
                        from collections.abc import Sequence
                        if self.skeletonDataNode:
                            allDns = self.setdefault("allDns", set())

                            # Add the index to the "allDns" set
                            try:
                                if isinstance(index[0], Sequence):
                                    index = index[0]
                                allDns.update(index)
                            except TypeError as ty:
                                pass

                        DataNodesConcepts[conceptName] = index
                        #dict.__setitem__(self, "DataNodesConcepts", DataNodesConcepts)

                    if conceptInfo['relation']:
                        _DataNodeBuilder__Logger.debug('%s is a relation'%(conceptName))
                        self.__buildRelationLink(vInfo, conceptInfo, keyDataName) # Build or update relation link

        if self.skeletonDataNode:
            if conceptName in skey:
                # Find the index of "conceptName" in skey
                index = skey.index(conceptName)

                # Join "conceptName" with the next element in skey
                keyInRootDataNode = "/".join(skey[index:index+2])

                # Add "/label" to the key if the concept has a label marked
                if conceptInfo['label']:
                    keyInRootDataNode += "/label"

                # Check if the key contains "<" and add it to the variable set if it does, otherwise add it to the property set
                if "<" in keyInRootDataNode:
                    self.__addVariableNameToSet((_key, keyInRootDataNode))
                else:
                    self.__addPropertyNameToSet((_key, keyInRootDataNode))
            else:
                # throw an exception
                raise Exception("The key does not contain conceptName")

        # Add key to the list of keys in order
        if self.skeletonDataNodeFull:
            KeysInOrder = dict.__getitem__(self, "KeysInOrder")
            KeysInOrder.append(_key)

        # Add value to the underling dictionary
        r = dict.__setitem__(self, _key, value)

        if not r:
            pass # Error when adding entry to dictionary ?

        self.collectTime(start)
        return r

    def __delitem__(self, key):
        """
        Overloaded __delitem__ method for the DataNodeBuilder class.
        This method is responsible for deleting a key-value pair from the dictionary-like object.

        Parameters:
        -----------
        key : any hashable type
            The key to be deleted from the dictionary.

        Returns:
        --------
        None
        """
        return dict.__delitem__(self, key)

    def __contains__(self, key):
        """
        Overloaded __contains__ method for the DataNodeBuilder class.
        This method checks if the key is present in the dictionary-like object.

        Parameters:
        -----------
        key : any hashable type
            The key to be checked for existence in the dictionary.

        Returns:
        --------
        bool
            True if the key exists, False otherwise.
        """
        return dict.__contains__(self, key)

    def __addGetDataNodeCounter(self):
        """
        Method to increment a counter that keeps track of the number of times the __getitem__ method is called.

        Parameters:
        -----------
        None

        Returns:
        --------
        None

        Side Effects:
        -------------
        - Updates the internal counter for __getitem__ calls.
        """
        counterName = 'Counter' + 'GetDataNode'
        if not dict.__contains__(self, counterName):
            dict.__setitem__(self, counterName, 1)
        else:
            currentCounter =  dict.__getitem__(self, counterName)
            dict.__setitem__(self, counterName, currentCounter + 1)

    def findDataNodesInBuilder(self, select=None, indexes=None):
        """
        Method to find data nodes that meet certain criteria within the DataNodeBuilder object.

        Parameters:
        -----------
        select : function or None, optional
            A function to apply to each DataNode to determine if it should be selected. Defaults to None.
        indexes : list or None, optional
            A list of indexes to specifically look for. Defaults to None.

        Returns:
        --------
        list
            A list of DataNodes that meet the given criteria.
        """
        existingRootDns = dict.__getitem__(self, 'dataNode') # DataNodes roots

        if not existingRootDns:
            foundDns = []
        else:
            foundDns = existingRootDns[0].findDatanodes(dns=existingRootDns, select=select, indexes=indexes)

        return foundDns

    def createFullDataNode(self, rootDataNode):
        """
        Method to create a full data node based on the current skeleton of the DataNodeBuilder object.

        Parameters:
        -----------
        rootDataNode : DataNode object
            The root data node to which attributes will be added.

        Returns:
        --------
        None

        Side Effects:
        -------------
        - Modifies internal state to reflect that a full data node has been created.
        - Logs time taken to create the full data node.

        Notes:
        ------
        - This method operates under the assumption that the DataNodeBuilder is initially in skeleton mode.
        """
        if not self.skeletonDataNodeFull:
            return # Do nothing if not in full skeleton mode

        startCreateFullDataNode = perf_counter()
        self.skeletonDataNodeFull = False # Set temporary flag to False to allow creation of full dataNode

        keysInOrder = dict.__getitem__(self, "KeysInOrder")

        for key in keysInOrder:
            # Run the original values through __setitem__ to build the full dataNode
            self.__setitem__(key, dict.__getitem__(self, key))

        if self.skeletonDataNode:
            # Get the "allDns" set from the data node, or create a new empty set if it doesn't exist
            allDns = self.get("allDns", set())

            # Iterate over the data nodes in "allDns" and add the "rootDataNode" attribute to them
            for dn in allDns:
                if dn == rootDataNode:
                    continue
                dn.attributes["rootDataNode"] = rootDataNode

        self.skeletonDataNodeFull = True # Return flag to the original

        endCreateFullDataNode = perf_counter()
        elapsedCreateFullDataNode = (endCreateFullDataNode - startCreateFullDataNode) * 1000
        self.myLoggerTime.info(f'Creating Full Datanode: {elapsedCreateFullDataNode}ms')

    def _getRootCandidates(self):
        """Returns list of root candidate DataNodes (no relationLinks or only 'contains')."""
        if not dict.__contains__(self, 'dataNode'):
            return []
        existingDns = dict.__getitem__(self, 'dataNode')
        roots = []
        for dn in existingDns:
            if not dn.relationLinks or all(r == "contains" for r in dn.relationLinks):
                roots.append(dn)
        return roots

    def _is_structural(self, dn):
        """Check if dn is a constraint/relation concept rather than a real data concept."""
        from .relation import Relation
        ont = dn.getOntologyNode()
        if ont.name == 'constraint':
            return True
        if isinstance(ont, Relation):
            return True
        if hasattr(ont, 'has_a') and callable(ont.has_a) and list(ont.has_a()):
            return True
        return False

    def isRootUnique(self):
        """
        Check whether the builder has a single unambiguous root DataNode.

        Returns True if there is exactly one root candidate (ignoring structural
        nodes like constraints and relations). Returns False when there are zero
        or multiple real root candidates, which means createBatchRootDN() or
        addBatchRootDN() should be called before getDataNode().

        Returns:
            bool
        """
        roots = self._getRootCandidates()
        if len(roots) <= 1:
            return len(roots) == 1
        # filter out structural nodes and check how many real concept types remain
        concept_roots = [d for d in roots if not self._is_structural(d)]
        return len(concept_roots) <= 1

    def needsBatchRootDN(self):
        """
        Check whether the builder needs a batch root DataNode.

        This is the inverse of isRootUnique() — returns True when there are
        multiple root candidates that should be wrapped under a single
        dummy/batch root before calling getDataNode().

        Returns:
            bool
        """
        return not self.isRootUnique()

    def addBatchRootDN(self):
        """
        Force-create a dummy batch root DataNode even when root candidates
        have different ontology types.

        Unlike createBatchRootDN() which bails out when roots have mixed types,
        this method always wraps all root candidates under a synthetic 'batch'
        concept. Useful when the root doesn't exist in the data structure but
        you still need a single entry point for inference / metric calculation.

        Raises:
            ValueError: If the builder has no DataNodes at all.
        """
        if not dict.__contains__(self, 'dataNode'):
            raise ValueError('DataNode Builder has no DataNode started yet')

        roots = self._getRootCandidates()
        if len(roots) <= 1:
            # nothing to wrap
            if not getProductionModeStatus():
                _DataNodeBuilder__Logger.info(
                    'addBatchRootDN: no wrapping needed, %d root candidate(s)' % len(roots))
            return

        # pick any root to grab the parent graph
        supGraph = None
        for r in roots:
            supGraph = r.getOntologyNode().sup
            if supGraph is not None:
                break
        if supGraph is None:
            raise ValueError('addBatchRootDN: none of the root candidates are connected to a graph')

        if 'batch' in supGraph.concepts:
            batchConcept = supGraph.concepts['batch']
        else:
            batchConcept = Concept(name='batch')
        supGraph.attach(batchConcept)

        batchRoot = DataNode(myBuilder=self, instanceID=0, instanceValue="", ontologyNode=batchConcept)
        for d in roots:
            batchRoot.addChildDataNode(d)

        self.__updateRootDataNodeList([batchRoot])

        typesInDNs = {d.getOntologyNode().name for d in roots}
        _DataNodeBuilder__Logger.info(
            'addBatchRootDN: created batch root wrapping %d nodes of types %s' % (len(roots), typesInDNs))

    def createBatchRootDN(self):
        """
        Creates a batch root DataNode when certain conditions are met.

        Conditions for creating a new batch root DataNode:
        - If the DataNodeBuilder object already has a single root DataNode, no new root DataNode will be created.
        - If the DataNodeBuilder object has DataNodes of different types, a batch root DataNode cannot be created.

        Parameters:
        -----------
        None

        Returns:
        --------
        None

        Side Effects:
        -------------
        - Modifies the 'dataNode' attribute of the DataNodeBuilder object.
        - Logs messages based on the production mode status and whether a new root DataNode is created or not.

        Raises:
        -------
        - ValueError: When the DataNodeBuilder object has no DataNodes, or existing DataNodes have no connected graph.

        Notes:
        ------
        - This method makes use of internal logging for debugging and timing.
        """
        if dict.__contains__(self, 'dataNode'):
            existingDns = dict.__getitem__(self, 'dataNode')

            noRelationRoots = []
            for dn in existingDns:
                # Consider nodes that either have no relationLinks or only have "contains" relation
                if not dn.relationLinks or all(relLink == "contains" for relLink in dn.relationLinks):
                    noRelationRoots.append(dn)
                    
            if len(noRelationRoots) == 0:
                _DataNodeBuilder__Logger.warn('No root DataNode candidates found - all DataNodes have non-contains relations')
                return  # Exit without creating batch

            if len(noRelationRoots) == 1:
                rootDn = noRelationRoots[0]
                if not getProductionModeStatus():
                    _DataNodeBuilder__Logger.info(f'No new Batch Root DataNode created - DataNode Builder already has single Root DataNode with id {rootDn.instanceID} of type {rootDn.getOntologyNode().name}')
                return

            # Check if there are more than one type of DataNodes in the builder
            typesInDNs = set()
            for i, d in enumerate(noRelationRoots):
                typesInDNs.add(d.getOntologyNode().name)

            # If there are more than one type of DataNodes in the builder, then it is not possible to create new Batch Root DataNode
            if len(typesInDNs) > 1:
                concept_types = {d.getOntologyNode().name for d in noRelationRoots if not self._is_structural(d)}
                if len(concept_types) <= 1:
                    _DataNodeBuilder__Logger.debug('DataNode Builder has DataNodes of different types: %s, not possible to create batch Datanode' % (typesInDNs))
                else:
                    _DataNodeBuilder__Logger.warning('DataNode Builder has DataNodes of different types: %s, not possible to create batch Datanode' % (typesInDNs))
                return

            # Create the Batch Root DataNode
            supGraph = noRelationRoots[1].getOntologyNode().sup
            if supGraph is None:
                raise ValueError('Not able to create Batch Root DataNode - existing DataNodes in the Builder have concept type %s not connected to any graph: %s'%(typesInDNs))

            batchRootDNValue = ""
            batchRootDNID = 0

            if 'batch' in supGraph.concepts:
                batchRootDNOntologyNode = supGraph.concepts['batch' ]
            else:
                batchRootDNOntologyNode = Concept(name='batch')
            supGraph.attach(batchRootDNOntologyNode)

            batchRootDN = DataNode(myBuilder = self, instanceID = batchRootDNID, instanceValue = batchRootDNValue, ontologyNode = batchRootDNOntologyNode)

            for i, d in enumerate(noRelationRoots):
                batchRootDN.addChildDataNode(d)

            # The new Root DataNode it the batch Root DataNode
            self.__updateRootDataNodeList([batchRootDN])

            if not getProductionModeStatus():
                _DataNodeBuilder__Logger.info('Created single Batch Root DataNode with id %s of type %s'%(batchRootDNID,batchRootDNOntologyNode))
            self.myLoggerTime.info('Created single Batch Root DataNode with id %s of type %s'%(batchRootDNID,batchRootDNOntologyNode))
        else:
            raise ValueError('DataNode Builder has no DataNode started yet')
        
    def findRootDataNode(self, dns, primaryRootConcept=None):
        """
        Find the root DataNode from a list of DataNodes based on relationLinks, impactLinks, and ontologyType.

        Args:
            dns (list): List of DataNodes to search through
            primaryRootConcept (optional): Concept or concept name (str) to
                select as root when it is present among ``dns``. Overrides the
                value stored on the builder via ``setPrimaryRootConcept``.

        Returns:
            DataNode: The identified root DataNode. Guaranteed to return a DataNode if dns is not empty.
            
        Notes:
            - A root DataNode is one with no incoming impactLinks (or only "contains" impactLinks)
            - ``constraint`` DataNodes are never picked unless they are the
              only candidates left.
            - If multiple candidates exist, prefers nodes with the rarest ontologyType
            - Falls back to the node with the most outgoing relationLinks
            - Always returns a DataNode if the input list is not empty
        """
        if not dns:
            _DataNodeBuilder__Logger.error('findRootDataNode called with empty dns list')
            return None

        # Honor an explicit developer request first. A matching DN short-circuits
        # all heuristics so the selection is stable and predictable.
        requestedConcept = primaryRootConcept if primaryRootConcept is not None else getattr(self, 'primaryRootConcept', None)
        if requestedConcept is not None:
            requestedName = requestedConcept.name if hasattr(requestedConcept, 'name') else requestedConcept
            for dn in dns:
                if dn.ontologyNode.name == requestedName:
                    _DataNodeBuilder__Logger.info(
                        f'Selected DataNode with id {dn.instanceID} of type {dn.ontologyNode.name} '
                        f'via explicit primaryRootConcept={requestedName}'
                    )
                    return dn
            _DataNodeBuilder__Logger.warning(
                f'primaryRootConcept={requestedName} requested but no matching DataNode found; '
                'falling back to automatic selection'
            )

        # Filter out nodes with non-"contains" incoming links (impactLinks)
        root_candidates = []
        for dn in dns:
            # Check if node has no impactLinks or only "contains" impactLinks
            has_non_contains_impact = any(
                link_type != "contains" 
                for link_type in dn.impactLinks.keys()
            )
            
            if not has_non_contains_impact:
                root_candidates.append(dn)
        
        # If no clear root candidates found, use all nodes as candidates
        if not root_candidates:
            _DataNodeBuilder__Logger.warning('No clear root DataNode found based on impactLinks, using all nodes as candidates')
            root_candidates = list(dns)

        # ``constraint`` is a bookkeeping concept, not a real root. Exclude it
        # from consideration unless it's literally all we have.
        non_constraint = [dn for dn in root_candidates if dn.ontologyNode.name != 'constraint']
        if non_constraint:
            root_candidates = non_constraint

        # If only one candidate, return it
        if len(root_candidates) == 1:
            return root_candidates[0]
        
        # ---  Multiple candidates - apply additional filtering
        
        # 1. Check for initial instanceID preference
        initialInstanceID = -1
        if "READER" in self:
            initialInstanceID = dict.__getitem__(self, "READER")
        else:
            initialInstanceID = 0
            
        # Check if any candidate matches the initial instanceID
        if initialInstanceID >= 0:
            for dn in root_candidates:
                if dn.instanceID == initialInstanceID:
                    _DataNodeBuilder__Logger.info(f'Selected DataNode with id {dn.instanceID} of type {dn.ontologyNode.name} based on matching initial instanceID {initialInstanceID}')
                    return dn
        
        # 2. Count occurrences of each ontologyType among candidates
        ontology_type_counts = {}
        for dn in root_candidates:
            ont_name = dn.ontologyNode.name
            ontology_type_counts[ont_name] = ontology_type_counts.get(ont_name, 0) + 1
        
        # Find the minimum count (rarest type)
        min_count = min(ontology_type_counts.values())
        
        # Filter to only nodes with the rarest ontologyType
        rarest_candidates = [
            dn for dn in root_candidates 
            if ontology_type_counts[dn.ontologyNode.name] == min_count
        ]
        
        if len(rarest_candidates) == 1:
            selected_root = rarest_candidates[0]
            _DataNodeBuilder__Logger.info(
                f'Selected DataNode with id {selected_root.instanceID} '
                f'of type {selected_root.ontologyNode.name} (rarest ontologyType with {min_count} occurrence(s))'
            )
            return selected_root
        
        # 3. Count outgoing relationLinks (excluding "contains")
        def count_outgoing_relations(dn):
            return sum(
                len(targets) 
                for rel_name, targets in dn.relationLinks.items() 
                if rel_name != "contains"
            )
        
        # Sort by number of outgoing relations (descending)
        rarest_candidates.sort(key=count_outgoing_relations, reverse=True)
        
        # 4. If still tied, prefer nodes with more children
        max_outgoing = count_outgoing_relations(rarest_candidates[0])
        tied_candidates = [
            dn for dn in rarest_candidates 
            if count_outgoing_relations(dn) == max_outgoing
        ]
        
        if len(tied_candidates) > 1:
            # Primary: most children; secondary: stable name/id ordering so the
            # result is reproducible across runs regardless of input order.
            tied_candidates.sort(
                key=lambda dn: (
                    -len(dn.getChildDataNodes() or []),
                    dn.ontologyNode.name,
                    dn.instanceID,
                )
            )

        selected_root = tied_candidates[0]
        
        _DataNodeBuilder__Logger.info(
            f'Multiple root candidates found. Selected DataNode with id {selected_root.instanceID} '
            f'of type {selected_root.ontologyNode.name} based on rarest ontologyType and relationLinks analysis'
        )
        
        return selected_root

    def getDataNode(self, context="interference", device='auto', primaryRootConcept=None):
        """
        Retrieves and returns the root DataNode from the DataNodeBuilder object based on the given context and device.

        Parameters:
        -----------
        context : str, optional
            The context under which to get the DataNode, defaults to "interference".
        device : str, optional
            The torch device to set for the DataNode, defaults to 'auto'.
        primaryRootConcept : Concept or str, optional
            Concept (or its name) that should be returned as the root when
            multiple root DataNodes exist. Overrides ``setPrimaryRootConcept``
            for this call only. When ``None`` (default), falls back to the
            builder-level preference and finally to automatic selection.

        Returns:
        --------
        DataNode or None
            Returns the root DataNode if it exists, otherwise returns None.
        """
        self.__addGetDataNodeCounter()

        if context=="interference":
            if self.skeletonDataNode:
                self.myLoggerTime.info("DataNode Builder is using skeleton datanode mode")
            if 'Counter' + '_setitem' in self:
                self.myLoggerTime.info("DataNode Builder the set method called - %i times"%(self['Counter' + '_setitem']))
            if 'DataNodeTime' in self:
                elapsedInMsDataNodeBuilder = sum(self['DataNodeTime'])/1000000
                self.myLoggerTime.info(f"DataNode Builder time usage - {elapsedInMsDataNodeBuilder:.5f}ms")

        # If DataNode is created then return it
        if dict.__contains__(self, 'dataNode'):
            existingDns = dict.__getitem__(self, 'dataNode')
            
            if len(existingDns) == 0:
                _DataNodeBuilder__Logger.error('Returning None - dataNode list is empty')
                return None
            
            # Use method to find the root DataNode
            returnDn = self.findRootDataNode(existingDns, primaryRootConcept=primaryRootConcept)
            
            if returnDn is None:
                _DataNodeBuilder__Logger.error('findRootDataNode returned None')
                return None

            # Set the torch device
            returnDn.current_device = device
            if returnDn.current_device == 'auto':
                returnDn.current_device = 'cpu'
                if torch.cuda.is_available():
                    returnDn.current_device = 'cuda'

            # Set current_dtype if consistent in builder
            if self.current_dtype:
                current_dtype_float = {d for d in self.current_dtype if 'float' in str(d)}
                if len(current_dtype_float) == 1:
                    returnDn.current_dtype = next(iter(current_dtype_float))
                    if not getProductionModeStatus():
                        _DataNodeBuilder__Logger.info(f'Set current_dtype to {returnDn.current_dtype} on root dataNode')
                elif current_dtype_float and current_dtype_float <= {torch.float32, torch.bfloat16, torch.float16}:
                    # AMP pattern: fp32 inputs + bf16/fp16 activations. Upcast
                    # to the highest precision present for loss/constraint math.
                    returnDn.current_dtype = torch.float32 if torch.float32 in current_dtype_float else torch.float16
                    if not getProductionModeStatus():
                        _DataNodeBuilder__Logger.info(f'Mixed-precision tensors {current_dtype_float} in builder; using {returnDn.current_dtype} on root dataNode')
                else:
                    _DataNodeBuilder__Logger.error(f'Inconsistent tensors dtypes in builder: {current_dtype_float} - all dtypes of provided tensors have to be the same')
                    raise ValueError(f'Inconsistent tensors dtypes in builder: {current_dtype_float}')

            if len(existingDns) != 1:
                typesInDNs = {d.getOntologyNode().name for d in existingDns}
                concept_types = {d.getOntologyNode().name for d in existingDns if not self._is_structural(d)}
                if len(concept_types) <= 1:
                    _DataNodeBuilder__Logger.debug(f'Returning dataNode with id {returnDn.instanceID} of type {returnDn.getOntologyNode().name} - there are total {len(existingDns)} dataNodes of types {typesInDNs}')
                else:
                    _DataNodeBuilder__Logger.warning(f'Returning dataNode with id {returnDn.instanceID} of type {returnDn.getOntologyNode().name} - there are total {len(existingDns)} dataNodes of types {typesInDNs}')
                    self.myLoggerTime.info(f'Returning dataNode with id {returnDn.instanceID} of type {returnDn.getOntologyNode().name} - there are total {len(existingDns)} dataNodes of types {typesInDNs}')
            else:
                if not getProductionModeStatus():
                    _DataNodeBuilder__Logger.info(f'Returning dataNode with id {returnDn.instanceID} of type {returnDn.getOntologyNode().name}')
                self.myLoggerTime.info(f'Returning dataNode with id {returnDn.instanceID} of type {returnDn.getOntologyNode().name}')

            if self.skeletonDataNode:
                variableSet = self.get("variableSet", {})
                variableSetDict = {k2: self[k1] for k1, k2 in dict(variableSet).items()}
                returnDn.attributes["variableSet"] = variableSetDict

                propertySet = self.get("propertySet", {})
                propertySetDict = {k2: self[k1] for k1, k2 in dict(propertySet).items()}
                returnDn.attributes["propertySet"] = propertySetDict

                allDns = self.get("allDns", set())
                for dn in allDns:
                    if dn == returnDn:
                        continue
                    dn.attributes["rootDataNode"] = returnDn

            return returnDn

        _DataNodeBuilder__Logger.error('Returning None - there are no dataNode')
        return None

    def getBatchDataNodes(self):
        """
        Retrieves and returns all DataNodes stored in the DataNodeBuilder object.

        Returns:
        --------
        list or None
            Returns a list of all existing DataNodes if they exist; otherwise returns None.

        Side Effects:
        -------------
        - Logs various messages about the internal state and time usage of the DataNodeBuilder object.

        Raises:
        -------
        None

        Notes:
        ------
        - This method makes use of internal logging for debugging and timing.
        - Uses findRootDataNode to identify the root, then returns all DataNodes at the same level.
        """
        self.__addGetDataNodeCounter()

        if 'Counter' + '_setitem' in self:
            self.myLoggerTime.info("DataNode Builder the set method called - %i times"%(self['Counter' + '_setitem' ]))
        if 'DataNodeTime' in self:
            # self['DataNodeTime'] is in nanoseconds, so divide by 1000000 to get milliseconds
            elapsedInMsDataNodeBuilder = sum(self['DataNodeTime'])/1000000
            self.myLoggerTime.info(f"DataNode Builder time usage - {elapsedInMsDataNodeBuilder:.5f}ms")

        if dict.__contains__(self, 'dataNode'):
            existingDns = dict.__getitem__(self, 'dataNode')
            
            if len(existingDns) == 0:
                _DataNodeBuilder__Logger.error('Returning None - dataNode list is empty')
                return None
            
            # Use findRootDataNode to determine the root
            rootDn = self.findRootDataNode(existingDns)
            
            if rootDn is None:
                _DataNodeBuilder__Logger.error('findRootDataNode returned None')
                return None
            
            # If the root is a batch node with children, return the children
            # Otherwise, return all existing DataNodes at the root level
            if rootDn.ontologyNode.name == 'batch' and rootDn.getChildDataNodes():
                batchChildren = rootDn.getChildDataNodes()
                if not getProductionModeStatus():
                    _DataNodeBuilder__Logger.info('Returning %i batch child dataNodes'%(len(batchChildren)))
                return batchChildren
            
            # Return all DataNodes that are at the same structural level as the root
            # (i.e., nodes with no non-contains impactLinks)
            batchLevelDns = []
            for dn in existingDns:
                has_non_contains_impact = any(
                    link_type != "contains" 
                    for link_type in dn.impactLinks.keys()
                )
                if not has_non_contains_impact:
                    batchLevelDns.append(dn)
            
            if len(batchLevelDns) > 0:
                if not getProductionModeStatus():
                    _DataNodeBuilder__Logger.info('Returning %i dataNodes - %s'%(len(batchLevelDns), batchLevelDns))
                return batchLevelDns

        _DataNodeBuilder__Logger.error('Returning None - there are no dataNodes')
        return None
