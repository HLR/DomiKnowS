// Preserve qualified IRIs. Every supported statement has an independent override.
export function importOWL(source: string, file: string) {
  const root = new DOMParser().parseFromString(
    source,
    "application/xml",
  ).documentElement;
  return readOntology(root, file);
}

export function readOntology(root: Element, file: string) {
  function children(el: Element) {
    return Array.from(el.childNodes).filter(
      (node) => node.nodeType === 1,
    ) as Element[];
  }
  if (
    root.localName !== "Ontology" ||
    (root.namespaceURI &&
      root.namespaceURI !== "http://www.w3.org/2002/07/owl#")
  )
    throw Error("Select an OWL/XML Ontology document.");
  const classes: Record<string, string> = {},
    relations: Record<string, string[]> = {},
    axioms: Record<string, any[]> = {},
    unsupported: string[] = [];
  const imports: string[] = [];
  const prefixes = new Map<string, string>([
    ["owl", "http://www.w3.org/2002/07/owl#"],
  ]);
  for (const el of children(root))
    if (el.localName === "Prefix")
      prefixes.set(
        (el.getAttribute("name") || "").replace(/:$/, ""),
        el.getAttribute("IRI") || "",
      );
  const operations: Record<string, string> = {
    SubClassOf: "sub",
    HasKey: "key",
    ObjectHasSelf: "self",
    DisjointObjectProperties: "disjointProperties",
    EquivalentObjectProperties: "equivalentProperties",
    EquivalentClasses: "equivalent",
    DisjointClasses: "disjoint",
    ObjectPropertyDomain: "domain",
    ObjectPropertyRange: "range",
    SubObjectPropertyOf: "subProperty",
    InverseObjectProperties: "inverse",
    TransitiveObjectProperty: "transitive",
    SymmetricObjectProperty: "symmetric",
    IrreflexiveObjectProperty: "irreflexive",
    AsymmetricObjectProperty: "asymmetric",
    ReflexiveObjectProperty: "reflexive",
    FunctionalObjectProperty: "functional",
    InverseFunctionalObjectProperty: "inverseFunctional",
    ObjectPropertyAssertion: "fact",
    NegativeObjectPropertyAssertion: "negative",
    ClassAssertion: "type",
    DifferentIndividuals: "different",
    SameIndividual: "same",
    ObjectIntersectionOf: "and",
    ObjectUnionOf: "or",
    ObjectComplementOf: "not",
    ObjectOneOf: "oneOf",
    ObjectSomeValuesFrom: "some",
    ObjectAllValuesFrom: "all",
    ObjectMinCardinality: "min",
    ObjectMaxCardinality: "max",
    ObjectExactCardinality: "exact",
  };
  function read(el: Element): any {
    const k = el.localName;
    if (["Class", "NamedIndividual", "ObjectProperty"].includes(k)) {
      let id = el.getAttribute("IRI");
      if (!id) {
        const value = el.getAttribute("abbreviatedIRI") || "",
          i = value.indexOf(":"),
          prefix = prefixes.get(value.slice(0, i));
        if (i < 0 || !prefix) throw Error("Unresolved prefix " + value);
        id = prefix + value.slice(i + 1);
      } else if (!/^[a-z][a-z0-9+.-]*:/i.test(id))
        id = new URL(
          id,
          root.getAttribute("xml:base") ||
            root.getAttribute("ontologyIRI") ||
            "",
        ).href;
      if (k === "Class") classes[id] = "Entity";
      if (k === "ObjectProperty") relations[id] = ["Entity", "Entity"];
      return id;
    }
    const args = children(el)
      .filter((e) => e.localName !== "Annotation")
      .map(read);
    if (k === "Declaration") return;
    if (k === "ObjectHasValue") return ["some", args[0], ["oneOf", args[1]]];
    if (k === "ObjectPropertyChain" && args.length >= 2)
      return ["chain", ...args];
    if (k === "SubObjectPropertyOf" && args[0]?.[0] === "chain")
      return [...args[0], args[1]];
    const op = operations[k];
    if (!op) throw Error("Unsupported " + k);
    if (op === "type" || op === "fact" || op === "negative")
      [args[0], args[1]] = [args[1], args[0]];
    if (k.endsWith("Cardinality")) {
      if (args.length === 1) args.push(prefixes.get("owl") + "Thing");
      const count = el.getAttribute("cardinality");
      if (!count || !/^\d+$/.test(count)) throw Error("Invalid cardinality");
      args.unshift(Number(count));
    }
    if (
      [
        "disjoint",
        "equivalent",
        "same",
        "subProperty",
        "equivalentProperties",
        "disjointProperties",
      ].includes(op) &&
      (args.length < 2 || (op === "subProperty" && args.length !== 2))
    )
      throw Error("Unsupported arity for " + k);
    return [op, ...args];
  }
  children(root).forEach((el, i) => {
    if (el.localName === "Import") {
      imports.push((el.textContent || "").trim());
      return;
    }
    if (["Prefix", "Annotation"].includes(el.localName)) return;
    try {
      const row = read(el);
      if (!row) return;
      const id = file + " · " + (i + 1) + " " + el.localName;
      if (
        row.length > 3 &&
        [
          "disjoint",
          "equivalent",
          "same",
          "equivalentProperties",
          "disjointProperties",
        ].includes(row[0])
      ) {
        for (let x = 1; x < row.length; x++)
          for (let y = x + 1; y < row.length; y++)
            axioms[id + " " + x + "-" + y] = [row[0], row[x], row[y]];
      } else axioms[id] = row;
    } catch (e) {
      unsupported.push(String(e));
    }
  });
  return { classes, relations, axioms, unsupported, imports };
}
