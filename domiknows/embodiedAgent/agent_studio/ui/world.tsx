import React, { useEffect, useState } from "react";
import { parse, parseDocument } from "yaml";
import CodeMirror from "@uiw/react-codemirror";
import { autocompletion, completeFromList } from "@codemirror/autocomplete";
import base from "../../world.json";
import { importOWL } from "./owl";

const keys = (obj: any) => Object.keys(obj || {});
const unique = (values: string[]) => Array.from(new Set(values));
const label = (s: string) => s.split(/[#/]/).pop() || s;
const put = (obj: any, k: string, value: any) => {
  const copy = { ...obj, [k]: value };
  if (value === undefined) delete copy[k];
  return copy;
};
function fresh(prefix: string, used: string[]) {
  let i = 1;
  while (used.includes(prefix + "_" + i)) i++;
  return prefix + "_" + i;
}
export function editYaml(text: string, patch: any) {
  const doc = parseDocument(text);
  if (doc.errors.length) throw doc.errors[0];
  const original = doc.toJS();
  function patchValue(path: string[], before: any, after: any) {
    if (JSON.stringify(before) === JSON.stringify(after)) return;
    if (
      before &&
      after &&
      typeof before === "object" &&
      typeof after === "object" &&
      !Array.isArray(before) &&
      !Array.isArray(after)
    ) {
      for (const k of keys(before))
        if (!Object.hasOwn(after, k)) doc.deleteIn([...path, k]);
      for (const k of keys(after))
        patchValue([...path, k], before[k], after[k]);
    } else doc.setIn(path, after);
  }
  for (const k of keys(patch)) patchValue([k], original[k], patch[k]);
  return doc.toString({ lineWidth: 0 });
}
export function checkConfig(cfg: any) {
  const w = cfg.world || {};
  const record = (obj: any) =>
    obj && typeof obj === "object" && !Array.isArray(obj);
  if (
    !record(cfg) ||
    !record(w) ||
    [
      "classes",
      "relations",
      "profiles",
      "overrides",
      "bindings",
      "evidence",
      "imports",
      "axioms",
    ].some((k) => w[k] !== undefined && !record(w[k])) ||
    keys(w.profiles).some((k) => !record(w.profiles[k])) ||
    keys(w.axioms).some((k) => !Array.isArray(w.axioms[k])) ||
    keys(cfg.actions).some((k) => !record(cfg.actions[k])) ||
    !Array.isArray(w.use || []) ||
    !Array.isArray(cfg.predicates || []) ||
    !Array.isArray(cfg.constraints || []) ||
    cfg.predicates?.some((v: any) => typeof v !== "string") ||
    cfg.constraints?.some(
      (v: any) =>
        !record(v) ||
        (v.formula !== undefined && typeof v.formula !== "string"),
    ) ||
    keys(w.classes).some(
      (k) => typeof w.classes[k] !== "string" || Object.hasOwn(base.classes, k),
    ) ||
    keys(w.relations).some(
      (k) => !Array.isArray(w.relations[k]) || w.relations[k].length !== 2,
    ) ||
    keys(w.bindings).some(
      (k) =>
        !Array.isArray(w.bindings[k]) ||
        ![2, 3].includes(w.bindings[k].length) ||
        w.bindings[k].some((v: any) => typeof v !== "string"),
    ) ||
    keys(w.imports).some((k) => !Array.isArray(w.imports[k])) ||
    (w.use || []).some(
      (k: any) => typeof k !== "string" || !Object.hasOwn(w.profiles || {}, k),
    )
  )
    throw Error(
      "Incomplete graph or rule definition. Correct the source to resume visual editing.",
    );
}
function Resolution({ world, rule, stage }: any) {
  const stages = stage
    ? [stage]
    : ["planning", "dispatch", "post", "completion"];
  return (
    <div className="resolution">
      {stages.map((s: string) => {
        const get = (map: any) => map?.[rule + "@" + s] ?? map?.[rule];
        const values = (world.use || []).filter(
          (k: string) => get(world.profiles?.[k]) !== undefined,
        );
        const override = get(world.overrides);
        if (override === undefined && !values.length) return null;
        const conflict =
          override === undefined &&
          new Set(values.map((k: string) => get(world.profiles[k]))).size > 1;
        const unresolved =
          conflict && (!world.strategy || world.strategy === "manual");
        const source =
          override !== undefined
            ? "agent"
            : conflict && world.strategy === "strict"
              ? values.find((k: string) => get(world.profiles[k]))
              : values[0];
        return (
          <div
            key={s}
            role={unresolved ? "alert" : undefined}
            data-help="An explicit agent setting takes precedence over active profiles."
          >
            {s} ·{" "}
            {unresolved
              ? "Resolve conflict before running"
              : ((override ?? get(world.profiles[source]))
                  ? "Enabled"
                  : "Disabled") +
                " by " +
                source}
            {values.length > 0 &&
              " · " +
                values
                  .map(
                    (k: string) =>
                      k + " " + (get(world.profiles[k]) ? "on" : "off"),
                  )
                  .join(", ")}
          </div>
        );
      })}
    </div>
  );
}
export function predicates(cfg: any) {
  return unique([
    ...keys(cfg?.observations),
    ...(Array.isArray(cfg?.predicates) ? cfg.predicates : []),
  ]);
}
function terms(cfg: any, temp: any = {}) {
  const w = cfg?.world || {};
  return {
    classes: { ...base.classes, ...w.classes, ...temp },
    relations: { ...base.relations, ...w.relations },
    axioms: { ...base.axioms, ...w.axioms },
  };
}
export function suggestions(cfg: any, temp: any = {}, objects: any = {}) {
  const { classes, relations } = terms(cfg, temp);
  return completeFromList(
    unique([
      ...keys(classes),
      ...keys(relations),
      ...keys(objects),
      ...keys(cfg?.actions),
      ...predicates(cfg),
      ...base.predicates,
      "ifL",
      "andL",
      "orL",
      "notL",
      "equivalenceL",
      "world",
      "classes",
      "relations",
      "bindings",
      "axioms",
      "observation",
      "scene",
      "objects",
      "instruction",
    ]).map((label) => ({ label, type: "variable" })),
  );
}
function Pick({ title, value, set, items, hint, empty }: any) {
  const [query, filter] = useState("");
  const opts = unique(items).filter(
    (k) =>
      !query || k === value || k.toLowerCase().includes(query.toLowerCase()),
  );
  return (
    <div
      className="world-pick"
      data-help={
        hint || "Select " + title.toLowerCase() + " from the active vocabulary."
      }
    >
      {title}
      {items.length > 25 && (
        <input
          type="search"
          aria-label={"Filter " + title}
          data-help={"Filter " + title + " choices by name."}
          placeholder="Filter choices…"
          value={query}
          onChange={(e) => filter(e.target.value)}
        />
      )}
      <select
        aria-label={title}
        data-help={
          hint ||
          "Select " + title.toLowerCase() + " from the active vocabulary."
        }
        value={value ?? ""}
        onChange={(e) => {
          set(e.target.value);
          filter("");
        }}
      >
        {empty && <option value="">{empty}</option>}
        {opts.map((x) => (
          <option key={x} value={x}>
            {x}
          </option>
        ))}
      </select>
    </div>
  );
}
export function FactEditor({ cfg, action, update }: any) {
  const names = predicates(cfg),
    spec = cfg.actions[action];
  const [fact, setFact] = useState(""),
    [arg, setArg] = useState("destination");
  const change = (patch: any) =>
    update({ actions: { ...cfg.actions, [action]: { ...spec, ...patch } } });
  return (
    <div className="world">
      {["requires", "effects"].map((key) => (
        <div key={key} className="facts">
          <b data-tip={key}>
            {key === "requires" ? "Preconditions" : "Effects"}
          </b>
          {keys(spec[key]).map((k) => (
            <div className="row" key={k}>
              <span data-help={"Declared agent predicate " + k}>{k}</span>
              <select
                aria-label={key + " " + k}
                data-help="Set the required or resulting truth value."
                value={String(spec[key][k])}
                onChange={(e) =>
                  change({
                    [key]: put(spec[key], k, e.target.value === "true"),
                  })
                }
              >
                <option>true</option>
                <option>false</option>
              </select>
              <button
                data-help={"Remove " + k + " from " + key}
                onClick={() => change({ [key]: put(spec[key], k, undefined) })}
              >
                Remove
              </button>
            </div>
          ))}
          <div className="row">
            <Pick
              title={"Add to " + key}
              empty="Choose fact…"
              value=""
              items={names.filter((k) => !(k in (spec[key] || {})))}
              set={(v: string) =>
                v && change({ [key]: put(spec[key], v, true) })
              }
            />
          </div>
        </div>
      ))}
      <div className="row">
        <Pick
          title="Shared predicate"
          empty="Choose predicate…"
          value={fact}
          items={base.predicates.filter((k) => !names.includes(k))}
          set={setFact}
        />
        <button
          data-help="Make this fact available to this agent and its examples."
          disabled={!fact}
          onClick={() => {
            update({ predicates: unique([...(cfg.predicates || []), fact]) });
            setFact("");
          }}
        >
          Declare fact
        </button>
      </div>
      <div className="row">
        <Pick
          title="Argument"
          items={["destination", "object", "source", "target", "tool", "agent"]}
          value={arg}
          set={setArg}
        />
        <Pick
          title="Candidate"
          empty="Select type…"
          items={keys(terms(cfg).classes)}
          value=""
          set={(v: string) => {
            if (!v) return;
            const arguments_ = { ...spec.arguments, [arg]: "str" };
            change({
              arguments: arguments_,
              candidates: (spec.candidates?.length
                ? spec.candidates
                : [{}]
              ).map((x: any) => ({ ...x, [arg]: v })),
            });
          }}
        />
      </div>
    </div>
  );
}
export function Formula({
  cfg,
  update,
  field,
  setField,
  formula,
  setFormula,
  rule,
  setRule,
}: any) {
  const names = predicates(cfg);
  const existing = (cfg.constraints || []).findIndex(
    (c: any) => c.name === rule && !!c.formula,
  );
  const [left, L] = useState(""),
    [right, R] = useState(""),
    [op, O] = useState("ifL"),
    [invert, I] = useState(false);
  useEffect(() => {
    const m = formula.match(
      /^(ifL|andL|orL|equivalenceL)\((\w+)\('op'\),\s*(notL\()?(\w+)\('op'\)\)?\)$/,
    );
    if (m) {
      O(m[1]);
      L(m[2]);
      I(!!m[3]);
      R(m[4]);
    }
  }, [formula]);
  const a = names.includes(left) ? left : names[0],
    b = names.includes(right) ? right : names[1] || names[0];
  const generated =
    a && b
      ? op +
        "(" +
        a +
        "('op'), " +
        (invert ? "notL(" : "") +
        b +
        "('op')" +
        (invert ? ")" : "") +
        ")"
      : "";
  const ruleName =
    rule.trim() ||
    fresh(
      "rule",
      (cfg.constraints || []).map((c: any) => c.name),
    );
  return (
    <>
      <div className="row">
        <Pick
          title="Action"
          empty="All actions"
          items={keys(cfg.actions)}
          value={field}
          set={setField}
        />
        <label data-help="Leave blank to generate a unique rule name.">
          Rule name
          <input
            value={rule}
            placeholder={ruleName}
            onChange={(e) => setRule(e.target.value)}
          />
        </label>
      </div>
      <div className="row">
        <Pick
          title="Operator"
          items={["ifL", "andL", "orL", "equivalenceL"]}
          value={op}
          set={(x: string) => {
            O(x);
            setFormula("");
          }}
        />
        <Pick
          title="First fact"
          items={names}
          value={a}
          set={(x: string) => {
            L(x);
            setFormula("");
          }}
        />
        <Pick
          title="Second fact"
          items={names}
          value={b}
          set={(x: string) => {
            R(x);
            setFormula("");
          }}
        />
        <label data-help="Negate the second fact.">
          <input
            type="checkbox"
            checked={invert}
            onChange={(e) => {
              I(e.target.checked);
              setFormula("");
            }}
          />{" "}
          Negate
        </label>
      </div>
      <div
        className="world-source"
        data-help="Edit the formula directly. Press Ctrl+Space for predicates and logical operators."
      >
        <CodeMirror
          value={formula || generated}
          onChange={setFormula}
          extensions={[autocompletion({ override: [suggestions(cfg)] })]}
          basicSetup={{ lineNumbers: false, autocompletion: false }}
        />
      </div>
      <button
        disabled={!formula && !generated}
        data-tip="Add formula"
        onClick={() => {
          const constraints = [...(cfg.constraints || [])];
          const value = {
            name: ruleName,
            ...(field ? { action: field } : {}),
            formula: formula || generated,
          };
          if (existing >= 0) {
            const { action, ...rest } = constraints[existing];
            constraints[existing] = { ...rest, ...value };
          } else constraints.push(value);
          update({ constraints });
          setRule("");
          setFormula("");
        }}
      >
        {existing >= 0 ? "Update formula" : "Add formula"}
      </button>
    </>
  );
}
function AxiomEditor({ cfg, change, classes, relations, axioms }: any) {
  const [op, O] = useState("sub"),
    [a, A] = useState("Cabinet"),
    [b, B] = useState("Container"),
    [p, P] = useState("contains"),
    [q, Q] = useState("inside"),
    [n, N] = useState(1),
    [edit, E] = useState("");
  const restriction = ["max", "min", "exact", "all", "some"].includes(op);
  const counted = ["max", "min", "exact"].includes(op);
  const unary = [
    "functional",
    "inverseFunctional",
    "transitive",
    "symmetric",
    "irreflexive",
    "reflexive",
    "asymmetric",
  ].includes(op);
  const pair = ["inverse", "subProperty", "disjointProperties"].includes(op);
  const byRole = unary || pair || ["domain", "range"].includes(op);
  const row = restriction
    ? ["sub", a, counted ? [op, n, p, b] : [op, p, b]]
    : byRole
      ? unary
        ? [op, p]
        : [op, p, pair ? q : b]
      : [op, a, b];
  const id = edit || fresh(op, keys(axioms));
  return (
    <details>
      <summary data-help="Build typed OWL object axioms. Replacing a shared rule changes only this agent.">
        Ontology rules
      </summary>
      <div className="row">
        <Pick
          title="Axiom"
          empty="New rule"
          items={keys(axioms)}
          set={E}
          value={edit}
        />
        <Pick
          title="Kind"
          value={op}
          set={O}
          items={[
            "sub",
            "equivalent",
            "disjoint",
            "domain",
            "range",
            "inverse",
            "subProperty",
            "disjointProperties",
            "functional",
            "inverseFunctional",
            "transitive",
            "symmetric",
            "irreflexive",
            "reflexive",
            "asymmetric",
            "min",
            "max",
            "exact",
            "all",
            "some",
          ]}
        />
      </div>
      {edit && (
        <code data-help="Original statement for this agent">
          {JSON.stringify(axioms[edit])}
        </code>
      )}
      <div className="row">
        {!byRole && (
          <Pick title="Class" value={a} set={A} items={keys(classes)} />
        )}
        {(restriction || byRole) && (
          <Pick title="Property" value={p} set={P} items={keys(relations)} />
        )}
        {counted && (
          <label data-help="Number of distinct related objects in the selected class.">
            Count
            <input
              type="number"
              value={n}
              min="0"
              onChange={(e) => N(Number(e.target.value))}
            />
          </label>
        )}
        {pair ? (
          <Pick
            title="Other property"
            value={q}
            set={Q}
            items={keys(relations)}
          />
        ) : (
          !unary && (
            <Pick
              title="Related class"
              value={b}
              set={B}
              items={keys(classes)}
            />
          )
        )}
      </div>
      <div className="row">
        <code data-help="Proposed normalized axiom">{JSON.stringify(row)}</code>
        <button
          data-help="Save this statement on the current agent."
          disabled={counted && (!Number.isInteger(n) || n < 0)}
          onClick={() => {
            const k = edit ? "replacement_" + id : id;
            change({
              axioms: put(cfg.world?.axioms, k, row),
              ...(edit
                ? { overrides: put(cfg.world?.overrides, id, false) }
                : {}),
            });
            E("");
          }}
        >
          {edit ? "Replace on agent" : "Add axiom"}
        </button>
      </div>
    </details>
  );
}
export function WorldEditor({ cfg, update }: any) {
  const w = cfg.world || {},
    { classes, relations, axioms } = terms(cfg);
  const [name, N] = useState(""),
    [parent, P] = useState("Container"),
    [to, T] = useState("Entity"),
    [search, S] = useState("");
  const [profile, F] = useState(""),
    [selected, B] = useState(""),
    [rule, R] = useState(""),
    [stage, G] = useState(""),
    [error, E] = useState("");
  const change = (patch: any) => update({ world: { ...w, ...patch } });
  const rules = unique([
    ...(cfg.constraints || [])
      .map((c: any) => c.name || c.template)
      .filter(Boolean),
    ...keys(base.rules),
    ...(cfg.extends ? base.safety : []),
    ...keys(axioms),
  ]);
  const current = rules.includes(rule) ? rule : rules[0],
    isAxiom = current in axioms;
  const id = current + (stage && !isAxiom ? "@" + stage : "");
  const profiles = w.profiles || {},
    use = w.use || [];
  const owner = selected in profiles ? selected : "";
  const values = owner ? profiles[owner] : w.overrides;
  function writeSetting(v: string) {
    const next = put(values, id, v === "" ? undefined : v === "Enabled");
    change(
      owner
        ? { profiles: { ...profiles, [owner]: next } }
        : { overrides: next },
    );
  }
  const filtered = keys(classes).filter((k) =>
    k.toLowerCase().includes(search.toLowerCase()),
  );
  return (
    <section className="world">
      <div className="row">
        <h3 data-help="Universal vocabulary with agent extensions and imported OWL statements.">
          World graph
        </h3>
        <span
          className="pill"
          data-help="Includes inherited and locally defined terms."
        >
          {keys(classes).length} concepts · {keys(relations).length} relations
        </span>
        <label
          className="file"
          data-help="Import OWL/XML declarations and supported object axioms into this agent."
        >
          Import OWL
          <input
            type="file"
            accept=".owl,.xml,.owx"
            onChange={async (e) => {
              const input = e.target,
                file = input.files?.[0];
              if (!file) return;
              try {
                const imported = importOWL(await file.text(), file.name);
                imported.unsupported.push(
                  ...imported.imports.map((id) => "Unresolved import " + id),
                );
                for (const k of keys(imported.axioms))
                  if (k in axioms) throw Error("Duplicate axiom " + k);
                change({
                  classes: { ...imported.classes, ...w.classes },
                  relations: { ...imported.relations, ...w.relations },
                  axioms: { ...w.axioms, ...imported.axioms },
                  imports: put(w.imports, file.name, imported.unsupported),
                });
                E("");
              } catch (err) {
                E(String(err));
              } finally {
                input.value = "";
              }
            }}
          />
        </label>
      </div>
      {error && <p role="alert">{error}</p>}
      {keys(w.imports).map((src) => (
        <p
          key={src}
          data-help="Unsupported statements are excluded from reasoning."
        >
          {src} ·{" "}
          {w.imports[src].length
            ? "Unsupported · run blocked — " + w.imports[src].join(", ")
            : "Imported"}
        </p>
      ))}
      <details>
        <summary data-help="Search concepts, inspect parent types and declare extensions.">
          Vocabulary and extensions
        </summary>
        <input
          type="search"
          placeholder="Find a concept"
          data-help="Search by name or full ontology identifier."
          value={search}
          onChange={(e) => S(e.target.value)}
        />
        <div className="terms">
          {filtered.map((k) => (
            <button
              key={k}
              data-help={
                k +
                " · " +
                (classes[k] || "Root concept") +
                " · select as parent"
              }
              onClick={() => P(k)}
            >
              {label(k)}
            </button>
          ))}
        </div>
        <div className="row">
          <label data-help="Only new terms need a name.">
            New name
            <input value={name} onChange={(e) => N(e.target.value)} />
          </label>
          <Pick
            title="Parent or domain"
            value={parent}
            items={keys(classes)}
            set={P}
          />
          <button
            disabled={!name.trim() || name.trim() in classes}
            data-help="Declare a new subtype for this agent."
            onClick={() => {
              change({ classes: put(w.classes, name.trim(), parent) });
              N("");
            }}
          >
            Add concept
          </button>
        </div>
        <div className="row">
          <Pick title="Range" value={to} items={keys(classes)} set={T} />
          <button
            data-help="Declare a relation from the selected domain to the selected range."
            disabled={!name.trim() || name.trim() in relations}
            onClick={() => {
              change({
                relations: put(w.relations, name.trim(), [parent, to]),
              });
              N("");
            }}
          >
            Add relation
          </button>
        </div>
        <div className="terms">
          {keys(relations).map((k) => (
            <div key={k} data-help={k}>
              {relations[k][0]} → <b>{label(k)}</b> → {relations[k][1]}
            </div>
          ))}
        </div>
      </details>
      <AxiomEditor {...{ cfg, change, classes, relations, axioms }} />
      <details>
        <summary data-help="Combine named profiles and override individual rules or stages.">
          Profiles and rule settings
        </summary>
        <div className="row">
          <label data-help="Name a reusable set of rule settings.">
            New profile
            <input value={profile} onChange={(e) => F(e.target.value)} />
          </label>
          <button
            data-help="Create and enable this collection."
            disabled={!profile.trim() || profile.trim() in profiles}
            onClick={() => {
              const k = profile.trim();
              change({ profiles: put(profiles, k, {}), use: [...use, k] });
              B(k);
              F("");
            }}
          >
            Add profile
          </button>
          <Pick
            title="Resolve conflicts"
            value={w.strategy || "manual"}
            set={(strategy: string) => change({ strategy })}
            items={["manual", "priority", "strict"]}
            hint="Manual requires an override. Priority uses the first profile. Strict prefers enabled checks."
          />
        </div>
        {unique([...use, ...keys(profiles)]).map((k, i) => (
          <div className="row" key={k}>
            <label data-help="Include this profile in the current agent.">
              <input
                type="checkbox"
                checked={use.includes(k)}
                onChange={() =>
                  change({
                    use: use.includes(k)
                      ? use.filter((p: string) => p !== k)
                      : [...use, k],
                  })
                }
              />{" "}
              {k}
            </label>
            <button
              disabled={!use.includes(k) || !i}
              data-help="Give this profile highest priority."
              onClick={() =>
                change({ use: [k, ...use.filter((p: string) => p !== k)] })
              }
            >
              Move first
            </button>
          </div>
        ))}
        <div className="row">
          <Pick
            title="Rule"
            items={rules}
            value={current}
            set={(v: string) => {
              R(v);
              B("");
              G("");
            }}
          />
          {!isAxiom && (
            <Pick
              title="Stage"
              empty="All stages"
              items={["planning", "dispatch", "post", "completion"]}
              value={stage}
              set={G}
            />
          )}
        </div>
        <Resolution
          world={w}
          rule={current}
          stage={isAxiom ? "scene" : stage}
        />
        <code data-help="Source definition for the selected rule.">
          {JSON.stringify(
            axioms[current] ||
              (base.rules as any)[current] ||
              cfg.constraints?.find(
                (c: any) => (c.name || c.template) === current,
              ),
          )}
        </code>
        <div className="row">
          <Pick
            title="Edit settings for"
            empty="Agent override"
            value={owner}
            items={keys(profiles)}
            set={B}
          />
          <Pick
            title="Setting"
            empty="Inherit"
            items={["Enabled", "Disabled"]}
            value={
              values?.[id] === undefined
                ? ""
                : values[id]
                  ? "Enabled"
                  : "Disabled"
            }
            set={writeSetting}
          />
          {!isAxiom && (
            <Pick
              title="Unresolved evidence"
              empty="Default"
              value={w.evidence?.[id] || ""}
              items={["block", "warn", "refresh", "replan", "infer"]}
              set={(v: string) =>
                change({ evidence: put(w.evidence, id, v || undefined) })
              }
            />
          )}
        </div>
      </details>
    </section>
  );
}

function previewInput(cfg: any, temp: any, scene: any) {
  const { classes, relations, axioms } = terms(cfg, temp),
    rows: any[] = [];
  for (const k of keys(classes))
    if (classes[k]) rows.push(["sub", k, classes[k]]);
  for (const k of keys(relations))
    rows.push(["domain", k, relations[k][0]], ["range", k, relations[k][1]]);
  const w = cfg.world || {};
  if (keys(w.imports).some((k) => w.imports[k].length))
    throw Error("Resolve unsupported ontology statements or missing imports.");
  for (const k of keys(axioms)) {
    const values = (w.use || [])
      .map((p: string) => w.profiles?.[p]?.[k])
      .filter((v: any) => v !== undefined);
    const setting = w.overrides?.[k];
    if (
      setting === undefined &&
      new Set(values).size > 1 &&
      (!w.strategy || w.strategy === "manual")
    )
      throw Error("Resolve profile conflict for " + k);
    if (
      (setting ??
        (w.strategy === "strict"
          ? values.some(Boolean) || !values.length
          : values[0])) !== false
    )
      rows.push(axioms[k]);
  }
  for (const k of keys(scene.objects)) rows.push(["type", k, scene.objects[k]]);
  for (const row of scene.relations || []) rows.push(["fact", ...row]);
  if (scene.distinct && keys(scene.objects).length > 1)
    rows.push(["different", ...keys(scene.objects)]);
  return rows;
}
function Preview({ cfg, temp, scene }: any) {
  const [report, setReport] = useState<any>();
  let data = "",
    error = "";
  try {
    data = JSON.stringify(previewInput(cfg, temp, scene));
  } catch (e) {
    error = String(e);
  }
  useEffect(() => {
    setReport(null);
    if (!data) return;
    let active = true;
    const worker = new Worker("/preview.js");
    worker.onmessage = (e) => {
      if (active) setReport(e.data);
    };
    worker.onerror = () => setReport({ status: "unavailable" });
    const timer = setTimeout(
      () => worker.postMessage({ axioms: JSON.parse(data) }),
      180,
    );
    const timeout = setTimeout(() => {
      worker.terminate();
      setReport((old: any) => old || { status: "timeout" });
    }, 6500);
    return () => {
      active = false;
      clearTimeout(timer);
      clearTimeout(timeout);
      worker.terminate();
    };
  }, [data]);
  if (error) return <p role="alert">{error}</p>;
  const asserted = new Set(
    JSON.parse(data)
      .filter((r: any) => r[0] === "type" || r[0] === "fact")
      .map((r: any) => JSON.stringify(r.slice(1))),
  );
  return (
    <details>
      <summary data-help="Local preview using the object reasoner. Submitted jobs check the graph independently.">
        Scene preview · {report?.status || "checking…"}
      </summary>
      {report?.reason && <p role="alert">{report.reason}</p>}
      <div className="terms">
        {report?.facts?.map((row: any) => (
          <div
            key={JSON.stringify(row)}
            data-help="Asserted or inferred scene fact"
          >
            {asserted.has(JSON.stringify(row)) ? "Asserted" : "Inferred"} ·{" "}
            {row.join(" · ")}
          </div>
        ))}
      </div>
    </details>
  );
}
export function usedTypes(samples: any[], temp: any) {
  const pending = samples.flatMap((s) =>
    Object.values(s?.scene?.objects || {}),
  ) as string[];
  const used: any = {};
  for (const k of pending)
    if (Object.hasOwn(temp, k) && !Object.hasOwn(used, k)) {
      used[k] = temp[k];
      pending.push(temp[k]);
    }
  return used;
}
export function promote(t: any, types: any) {
  const cfg = parse(t.yaml),
    w = cfg.world || {},
    temp = { ...t.temporary };
  for (const k of keys(types)) {
    const seen = new Set<string>();
    let parent = k;
    while (Object.hasOwn(types, parent)) {
      if (seen.has(parent)) throw Error("Cyclic temporary concept " + parent);
      seen.add(parent);
      parent = types[parent];
    }
    if (!Object.hasOwn(terms(cfg).classes, parent))
      throw Error("Missing parent " + parent);
    if (k in terms(cfg).classes || k in terms(cfg).relations)
      throw Error("Resolve duplicate concept " + k + " before promotion.");
    delete temp[k];
  }
  return {
    temporary: temp,
    yaml: editYaml(t.yaml, {
      world: { ...w, classes: { ...w.classes, ...types } },
    }),
  };
}
export function Scene({ t, set, notify }: any) {
  const [index, J] = useState(0),
    [kind, K] = useState("Cabinet"),
    [name, N] = useState(""),
    [obj, H] = useState(""),
    [rel, L] = useState("inside"),
    [target, T] = useState(""),
    [fact, F] = useState("");
  const temp = t.temporary || {};
  let cfg: any = {},
    samples: any[] = [],
    error = "";
  try {
    cfg = parse(t.yaml) || {};
    checkConfig(cfg);
    samples = JSON.parse(t.samples);
    if (
      !Array.isArray(samples) ||
      !samples.length ||
      samples.some(
        (s) =>
          !s ||
          typeof s !== "object" ||
          Array.isArray(s) ||
          (s.scene &&
            (!s.scene.objects ||
              typeof s.scene.objects !== "object" ||
              Array.isArray(s.scene.objects) ||
              Object.values(s.scene.objects).some(
                (v) => typeof v !== "string",
              ) ||
              !Array.isArray(s.scene.relations || []) ||
              s.scene.relations?.some(
                (r: any) => !Array.isArray(r) || r.length !== 3,
              ))),
      )
    )
      throw Error("Expected an array of examples and valid scene relations.");
    const { classes, relations } = terms(cfg, temp);
    for (const sample of samples) {
      if (sample.scene === undefined) continue;
      const s = sample.scene;
      if (
        !s ||
        keys(s).some(
          (k) => !["objects", "relations", "distinct"].includes(k),
        ) ||
        (s.distinct !== undefined && typeof s.distinct !== "boolean") ||
        (s.relations !== undefined && !Array.isArray(s.relations))
      )
        throw Error(
          "Expected objects, relations and an optional distinct flag.",
        );
      for (const [id, type] of Object.entries(s.objects))
        if (!id || !Object.hasOwn(classes, type as string))
          throw Error("Unknown scene type or invalid object " + id);
      for (const [a, p, b] of s.relations || [])
        if (
          ![a, p, b].every((v) => typeof v === "string") ||
          !Object.hasOwn(s.objects, a) ||
          !Object.hasOwn(s.objects, b) ||
          !Object.hasOwn(relations, p)
        )
          throw Error("Unresolved scene reference in " + [a, p, b].join(" · "));
    }
  } catch (e) {
    error = String(e);
    samples = [];
    cfg = {};
  }
  const i = index < samples?.length ? index : 0,
    sample = Array.isArray(samples) ? samples[i] || {} : {},
    scene = sample.scene || {},
    objects = scene.objects || {},
    rows = scene.relations || [];
  const { classes, relations } = terms(cfg, temp);
  const type = kind in classes ? kind : "Cabinet",
    subject = obj in objects ? obj : keys(objects)[0];
  function isa(k: string, expected: string) {
    const seen = new Set<string>();
    while (k && !seen.has(k)) {
      if (k === expected) return true;
      seen.add(k);
      k = classes[k];
    }
    return false;
  }
  const properties = keys(relations).filter((k) =>
    isa(objects[subject], relations[k]?.[0]),
  );
  const prop = properties.includes(rel) ? rel : properties[0];
  const targets = keys(objects).filter((k) =>
    isa(objects[k], relations[prop]?.[1]),
  );
  const end = targets.includes(target) ? target : targets[0];
  const save = (patch: any) => {
    const copy = samples.slice();
    copy[i] = { ...sample, ...patch };
    set({ samples: JSON.stringify(copy, null, 2), step: 0 });
  };
  const change = (patch: any) => save({ scene: { ...scene, ...patch } });
  const names = predicates(cfg),
    obs = sample.observation || {};
  const json = (
    <div
      className="world-source"
      data-help="Edit examples directly. Use Ctrl+Space to select vocabulary and object identifiers."
    >
      <label>Examples · editable JSON array</label>
      <CodeMirror
        height="210px"
        basicSetup={{ autocompletion: false }}
        extensions={[
          autocompletion({ override: [suggestions(cfg, temp, objects)] }),
        ]}
        value={t.samples}
        onChange={(samples: string) => set({ samples, step: 0 })}
      />
    </div>
  );
  if (error)
    return (
      <>
        <p role="alert">{error}</p>
        {json}
      </>
    );
  return (
    <>
      <section className="world">
        <div className="row">
          <h3 data-help="Build a scene from this agent’s active vocabulary.">
            Scene editor
          </h3>
          <Pick
            title="Example"
            value={String(i + 1)}
            set={(s: string) => J(Number(s) - 1)}
            items={samples.map((_, j) => String(j + 1))}
          />
          <button
            data-help="Copy the example into a separate scene in this tab."
            onClick={() => {
              set({ samples: JSON.stringify([...samples, sample], null, 2) });
              J(samples.length);
            }}
          >
            Duplicate example
          </button>
        </div>
        <div className="row">
          <Pick title="Concept" value={type} set={K} items={keys(classes)} />
          <label data-help="Leave empty to generate an identifier.">
            Object or new type
            <input
              value={name}
              placeholder={fresh(label(type), keys(objects))}
              onChange={(e) => N(e.target.value)}
            />
          </label>
          <button
            data-help="Create a scene object of the selected type."
            disabled={name.trim() in objects}
            onClick={() => {
              const id = name.trim() || fresh(label(type), keys(objects));
              change({ objects: put(objects, id, type) });
              H(id);
              N("");
            }}
          >
            Add object
          </button>
          <button
            data-help="Make a temporary subtype available to every example in this tab."
            disabled={!name.trim() || name.trim() in classes}
            onClick={() => {
              set({ temporary: put(temp, name.trim(), type) });
              K(name.trim());
              N("");
            }}
          >
            New temporary type
          </button>
        </div>
        {keys(temp).map((k) => (
          <div key={k} className="row">
            <span data-help="Temporary concepts stay out of exported YAML.">
              {k} · {temp[k]} · temporary
            </span>
            <button
              data-help="Add this type and its temporary ancestors to the agent."
              onClick={() => {
                try {
                  set(
                    promote(
                      t,
                      usedTypes([{ scene: { objects: { example: k } } }], temp),
                    ),
                  );
                } catch (e) {
                  notify(String(e));
                }
              }}
            >
              Promote
            </button>
          </div>
        ))}
        {keys(objects).map((k) => (
          <div key={k} className="row">
            <span data-help="Scene object and its declared type.">
              {k} · {objects[k]}
            </span>
            <button
              data-help="Remove this object and all of its scene relations."
              onClick={() =>
                change({
                  objects: put(objects, k, undefined),
                  relations: rows.filter((r: any) => r[0] !== k && r[2] !== k),
                })
              }
            >
              Remove
            </button>
          </div>
        ))}
        {!!subject && (
          <>
            <div className="row">
              <Pick
                title="Subject"
                items={keys(objects)}
                value={subject}
                set={H}
              />
              <Pick title="Relation" items={properties} value={prop} set={L} />
              <Pick title="Target" items={targets} value={end} set={T} />
              <button
                data-help="Assert a typed relation between the two objects."
                disabled={
                  !end ||
                  !prop ||
                  rows.some(
                    (r: any) =>
                      r[0] === subject && r[1] === prop && r[2] === end,
                  )
                }
                onClick={() =>
                  change({ relations: [...rows, [subject, prop, end]] })
                }
              >
                Add relation
              </button>
            </div>
            <label data-help="Explicitly assert that all objects are different individuals.">
              <input
                type="checkbox"
                checked={!!scene.distinct}
                onChange={(e) => change({ distinct: e.target.checked })}
              />{" "}
              Objects are distinct
            </label>
          </>
        )}
        {rows.map((r: string[], j: number) => (
          <div className="row" key={j}>
            <code data-help="Asserted scene relation">{r.join(" → ")}</code>
            <button
              data-help="Delete this assertion."
              onClick={() =>
                change({
                  relations: rows.filter((_: any, n: number) => n !== j),
                })
              }
            >
              Remove
            </button>
          </div>
        ))}
        {names.length > 0 && (
          <>
            <h4 data-help="Observed values supplied to this example.">
              Observations
            </h4>
            <div className="row">
              {names.map((k) => (
                <Pick
                  key={k}
                  title={k}
                  value={
                    obs[k] === undefined || obs[k] === null
                      ? ""
                      : String(obs[k])
                  }
                  empty="Unknown"
                  items={["true", "false"]}
                  set={(v: string) =>
                    save({
                      observation: put(obs, k, v === "" ? null : v === "true"),
                    })
                  }
                />
              ))}
            </div>
            {subject && (
              <div className="row">
                <Pick
                  title="Agent fact"
                  empty="Choose fact…"
                  value={fact}
                  items={names}
                  set={F}
                />
                <button
                  data-help="Infer this Boolean predicate from the selected relation for this agent."
                  disabled={
                    !fact ||
                    !prop ||
                    !end ||
                    objects[subject] in temp ||
                    objects[end] in temp
                  }
                  onClick={() =>
                    set({
                      yaml: editYaml(t.yaml, {
                        world: {
                          ...cfg.world,
                          bindings: put(cfg.world?.bindings, fact, [
                            subject,
                            prop,
                            end,
                          ]),
                        },
                      }),
                    })
                  }
                >
                  Bind relation
                </button>
                <button
                  data-help="Bind the selected predicate to membership of the subject in the selected type."
                  disabled={!fact || type in temp || objects[subject] in temp}
                  onClick={() =>
                    set({
                      yaml: editYaml(t.yaml, {
                        world: {
                          ...cfg.world,
                          bindings: put(cfg.world?.bindings, fact, [
                            subject,
                            type,
                          ]),
                        },
                      }),
                    })
                  }
                >
                  Bind type
                </button>
              </div>
            )}
          </>
        )}
        {keys(cfg.world?.bindings).map((k) => (
          <div key={k} className="row">
            <code data-help="Scene evidence used by this agent across examples.">
              {k} ← {cfg.world.bindings[k].join(" · ")}
            </code>
            <button
              data-help="Remove the inference binding from the agent."
              onClick={() =>
                set({
                  yaml: editYaml(t.yaml, {
                    world: {
                      ...cfg.world,
                      bindings: put(cfg.world.bindings, k, undefined),
                    },
                  }),
                })
              }
            >
              Unbind
            </button>
          </div>
        ))}
        <Preview cfg={cfg} temp={temp} scene={scene} />
      </section>
      {json}
    </>
  );
}
