import React, {useEffect, useMemo, useState} from "react";
import tasks from "./automata.json";
import {timeline, witnessState, type Analysis, type Model, type Word} from "./lassoTrace";

const demo: Model = {
  symbols: ["start", "patrol", "charge"],
  initial: [1,0,0],
  transition: [[0,1,0],[0,.65,.35],[0,1,0]],
  emission: [[1,0,0],[0,1,0],[0,0,1]]
};
const defaults: Word = {prefix:["start"], loop:["patrol","charge"], accepting:[2]};
const label = (n: number) => n === -1 ? "Start" : "H" + n;
const pct = (p: number) => p > 0 && p < .0001 ? p.toExponential(2) : +(p*100).toFixed(2) + "%";
const format = (m: Model) => JSON.stringify(m,null,2);
const names = (states:number[]) => states.map(label).join(" · ") || "∅";

function preset(name: string, path = "") {
  const task = tasks.find(t => t.name === name);
  if (task) {
    const m = task.hmm;
    return {model:m, word:{prefix:[...path].map(i=>m.symbols[Number(i)]),
      loop:m.symbols.slice(0,2), accepting:[1]}};
  }
  if (name === "Two periods") return {
    model:{symbols:["tick"],initial:[1,0],transition:[[0,1],[1,0]],emission:[[1],[1]]},
    word:{prefix:[],loop:["tick"],accepting:[1]}
  };
  return {model:demo, word:name === "Transient visit" ?
    {prefix:["start","patrol","charge"],loop:["patrol"],accepting:[2]} : defaults};
}

type Frame = ReturnType<ReturnType<typeof timeline>>;
function Diagram({model,word,f,run,support}: {
  model:Model; word:Word; f:Frame; run:(number|undefined)[]; support:boolean
}) {
  const id = React.useId().replaceAll(":","");
  const states = model.initial.map((_,i)=>i);
  const sources = f.active.includes(-1) ? [-1] : states;
  const height = Math.max(130,states.length*62+30);
  const y = (s:number) => s===-1 ? height/2+9 : 23+(s+.5)*(height-23)/states.length;
  const token = model.symbols.indexOf(f.symbol);
  const edges = sources.flatMap(source=>states.map(target=>{
    const p = (source===-1 ? model.initial : model.transition[source])[target];
    const enabled = f.edges.some(e=>e.source===source && e.target===target);
    const chosen = run[0]===source && run[1]===target;
    return {source,target,p,enabled,chosen};
  })).filter(e=>support ? e.enabled : e.p>0).sort((a,b)=>Number(a.chosen)-Number(b.chosen));
  const title = support ? "Büchi · supported transitions" : "HMM · transition and emission";
  function node(s:number, left:boolean) {
    const active = (left ? f.active : f.next).includes(s);
    const final = support && [word.accepting,...word.extraSets || []].some(group=>group.includes(s));
    return <g key={s} transform={`translate(${left?48:302},${y(s)})`}>
      <circle r="21" stroke={active?"#06776d":"#aebfcb"} strokeWidth="2" fill={active?"#dcf7ee":"#f5f8fa"}/>
      {final && <circle r="17" fill="none" stroke="#6551ab" strokeWidth="2"/>}
      <text y="4">{label(s)}</text>
      {!support && !left && <text x="54" y="4">{pct(model.emission[s][token])}</text>}
    </g>;
  }
  return <section>
    <h3>{title}</h3>
    <svg viewBox={`0 0 392 ${height}`} role="img" aria-label={title}>
      <defs>{["#bed0d9","#0a8275","#6948bf"].map((color,i)=>
        <marker key={color} id={id+i} markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto" markerUnits="userSpaceOnUse">
          <path d="M0 0L6 3L0 6Z" fill={color}/>
        </marker>)}</defs>
      <text x="48" y="14">Now</text><text x="302" y="14">Next</text>
      {!support && <text x="357" y="14">Emit</text>}
      {edges.map(({source,target,p,chosen,enabled})=>{
        const color = chosen?2:enabled?1:0;
        const a=y(source), b=y(target);
        return <g key={source+"/"+target}>
          <title>{label(source)} → {label(target)} · {support?f.symbol:pct(p)}</title>
          <path d={`M70 ${a} C137 ${a} 214 ${b} 279 ${b}`} fill="none"
            stroke={["#bed0d9","#0a8275","#6948bf"][color]} strokeWidth={chosen?3.5:enabled?2:1.3}
            markerEnd={`url(#${id+color})`}/>
          {!support && states.length<=3 && <text className="edgeLabel" x={a===b?175:125}
            y={a===b?a-5:a+.17*(b-a)+(a<b?8:-4)}>{pct(p)}</text>}
        </g>;
      })}
      {sources.map(s=>node(s,true))}{states.map(s=>node(s,false))}
      {support && !edges.length && <text x="173" y={height/2}>No successor</text>}
    </svg>
    <p>{support ? "Double rings mark members of accepting sets. Each arrow has positive support for this symbol." :
      "Arrows show initial or transition probability. Emit is the next state’s probability of this symbol."}</p>
  </section>;
}

export function Lasso({api,trace,inspect}:{api:(path:string,body:any)=>Promise<Analysis>;trace?:{task:string;path:string};
  inspect:(input:{symbols:string[];prefix:string[];loop:string[]})=>void}) {
  const initial = preset(trace?.task || "", trace?.path);
  const [name,choose] = useState(trace?.task || "Patrol and charge");
  const [model,change] = useState<Model>(initial.model);
  const [word,setWord] = useState<Word>(initial.word);
  const groups = [word.accepting,...word.extraSets || []];
  const membership = (s:number)=>groups.flatMap((g,i)=>g.includes(s)?["F"+(i+1)]:[]).join(", ");
  const [draft,write] = useState(format(initial.model));
  const [result,show] = useState<Analysis>();
  const [error,warn] = useState("");
  const [step,seek] = useState(0);
  const [playing,play] = useState(false);
  const [cycle,select] = useState(0);
  const [customError,invalid] = useState("");
  function edit(next:Word) {show(undefined);setWord(next)}
  useEffect(()=>{
    let current=true;
    show(undefined); warn(""); play(false); seek(0); select(0);
    if (!word.loop.length) warn("Add at least one symbol to the repeating loop.");
    else api("lasso",{...model,prefix:word.prefix,loop:word.loop,accepting_sets:groups}).then(r=>{if(current)show(r)}).catch(e=>{if(current)warn(e.message)});
    return ()=>{current=false};
  },[model,word,api]);
  useEffect(()=>{
    if (!playing) return;
    const timer=setInterval(()=>seek(i=>i+1),1050);
    return ()=>clearInterval(timer);
  },[playing]);
  function go(i:number){play(false);seek(Math.max(0,i))}
  function load(n:string,m:Model,w:Word) {
    choose(n);change(m);write(format(m));edit(w);invalid("");show(undefined);go(0);
  }
  async function convert() {
    try {
      const m = JSON.parse(draft);
      const w = {prefix:[], loop:[m.symbols[0]], accepting:[0]};
      await api("lasso",{...m,...w});
      load("Custom",m,w);
    } catch(e) {invalid(String(e))}
  }
  const cursor = useMemo(()=>result && word.loop.length ? timeline(word,result) : undefined,[result,word]);
  const f = cursor?.(step);
  const witness = result?.witnesses[cycle];
  const run = [witnessState(witness,step),witnessState(witness,step+1)];
  const offset = step - word.prefix.length;
  const phase = offset < 0 ? -1 : offset % word.loop.length;
  const entry = witness ? witness.lead.length-1 : -1;
  function strip(part:"prefix"|"loop"){
    const symbols=word[part], prefix=part==="prefix";
    return <div className="wordStrip">
      <strong>{prefix?"Prefix":"Loop ↻"}</strong>
      {!symbols.length && <span>{prefix?"ε · empty":"Empty"}</span>}
      {symbols.map((x,i)=><button key={i} className={(prefix?step:phase)===i?"current":""}
        onClick={()=>go(prefix?i:word.prefix.length+i)} title="Jump to this position">{x}</button>)}
      {!prefix && <b>ω</b>}
      <select aria-label={"Append to "+part} value="" disabled={symbols.length>=(prefix?24:12)}
        onChange={e=>edit({...word,[part]:[...symbols,e.target.value]})}>
        <option value="" disabled>+ Add</option>
        {model.symbols.map(x=><option key={x}>{x}</option>)}
      </select>
      <button disabled={!symbols.length} aria-label={"Remove last "+part+" symbol"}
        onClick={()=>edit({...word,[part]:symbols.slice(0,-1)})}>⌫</button>
    </div>;
  }
  return <div className="lasso">
    <section>
      <div className="row"><h2>Infinite lasso</h2>
        <select aria-label="Lasso example" value={name} onChange={e=>{
          const n=e.target.value, p=preset(n, n===trace?.task?trace.path:""); load(n,p.model,p.word);
        }}>
          {["Patrol and charge","Transient visit","Two periods",...tasks.map(t=>t.name)].map(n=><option key={n}>{n}</option>)}
          {name==="Custom" && <option>Custom</option>}
        </select>
      </div>
      <p>Read the prefix once, then repeat the loop forever. A run accepts if it visits a double-ring state infinitely often.</p>
      {tasks.some(t=>t.name===name) && <p>Illustrative task HMM · checks hidden-state recurrence only. The bounded task rules and simulator are outside this check.</p>}
      {strip("prefix")}{strip("loop")}
      <button disabled={!word.loop.length} onClick={()=>inspect({symbols:model.symbols,prefix:word.prefix,loop:word.loop})}>
        Check this word against temporal rules
      </button>
      <h3>Generalized Büchi acceptance</h3>
      <p>One run must visit every set infinitely often. Visits can occur on different steps.</p>
      {groups.map((group,k)=><div className="wordStrip" key={k}>
        <strong>F{k+1}</strong>
        {model.initial.map((_,i)=><label key={i}><input type="checkbox" checked={group.includes(i)}
          aria-label={"F"+(k+1)+" "+label(i)} onChange={e=>{
            const next=groups.slice();
            next[k]=e.target.checked?[...group,i]:group.filter(n=>n!==i);
            edit({...word,accepting:next[0],extraSets:next.slice(1)});
          }}/>{label(i)}</label>)}
        {!group.length && <span className="no">Empty set rejects every run</span>}
        {k>0 && <button onClick={()=>edit({...word,extraSets:groups.slice(1).filter((_,j)=>j!==k-1)})}>Remove F{k+1}</button>}
      </div>)}
      <button disabled={groups.length>=10} onClick={()=>edit({...word,extraSets:[...groups.slice(1),[]]})}>Add accepting set</button>
      <details><summary>Edit HMM and convert to Büchi</summary>
        <p>Use 1–5 states and 1–12 symbols. Rows sum to one. Emission columns follow symbol order. Conversion resets the word and selects H0.</p>
        <textarea rows={9} aria-label="HMM parameters" value={draft} onChange={e=>write(e.target.value)}/>
        <button onClick={convert}>Convert HMM</button>
        {customError && <p role="alert">{customError}</p>}
      </details>
    </section>
    {error && <p role="alert">{error}</p>}
    {!result && !error && <p role="status">Checking infinite continuation…</p>}
    {result && f && <>
      <section>
        <div className="row"><h3 className={result.accepted?"yes":"no"}>{result.accepted?"Accepted":"Rejected"} · infinite word</h3>
          <button onClick={()=>go(0)}>Reset</button><button disabled={!step} onClick={()=>go(step-1)}>Back</button>
          <button onClick={()=>play(!playing)}>{playing?"Pause":"Play"}</button>
          <button className="primary" onClick={()=>go(step+1)}>Next step →</button>
        </div>
        <div className="row" role="status"><b>Step {step} · {offset<0?"Prefix":`Loop ${1+Math.floor(offset/word.loop.length)} · position ${phase+1}`}</b>
          <span>{names(f.active)} → <strong>{f.symbol}</strong> → {names(f.next)}</span></div>
        <p>Green marks active states and supported edges. {witness && <>Purple follows one {result.accepted?"accepting":"surviving"} run.</>}</p>
      </section>
      <div className="lassoPair">
        <Diagram {...{model,word,f,run}} support={false}/>
        <Diagram {...{model,word,f,run}} support/>
      </div>
      <section>
        <div className="row"><h3>{result.accepted?"Accepting cycle":witness?"Nonaccepting cycle":"All branches terminate"}</h3>
          {result.witnesses.length>1 && <select aria-label="Cycle component" value={cycle} onChange={e=>{select(+e.target.value);go(0)}}>
            {result.witnesses.map((_,i)=><option value={i} key={i}>Component {i+1}</option>)}</select>}
          {witness && <button onClick={()=>go(entry)}>Jump to cycle</button>}
        </div>
        {witness ? <>
          <p>Entry at step {entry} · Transitions per cycle {witness.cycle.length-1} · Loop repetitions per cycle {(witness.cycle.length-1)/word.loop.length}</p>
          <div className="cyclePath" aria-label="Cycle path">
            {witness.cycle.map((s,i)=>{
              const pos=(witness.phase+i)%word.loop.length;
              const active=step>=entry && (step-entry)%(witness.cycle.length-1)===i;
              return <React.Fragment key={i}><button aria-label={`Cycle state ${label(s)} at step ${entry+i}`}
                onClick={()=>go(entry+i)} className={(membership(s)?"final ":"")+(active?"current":"")}>{label(s)} · {pos+1} {membership(s)}</button>
                {i<witness.cycle.length-1 && <span>{word.loop[pos]} →</span>}</React.Fragment>
            })} ↻
          </div>
          <p>Each node pairs a hidden state with its next loop position. {result.accepted?"This cycle visits every accepting set.":"No reachable cycle visits every accepting set."}</p>
          {groups.map((g,i)=><span key={i} className={witness.cycle.some(s=>g.includes(s))?"yes":"no"}>
            F{i+1} · {witness.cycle.some(s=>g.includes(s))?"visited":"missing"}{g.includes(run[0])?" · active":""}{" "}</span>)}
        </> : <p>The word eventually has no supported transition. No infinite run exists.</p>}
        <details><summary>All converted edges · {result.edges.length}</summary>
          {result.edges.map((e,i)=><div key={i} className={f.edges.includes(e)?"yes":""}>
            {label(e.source)} → {e.symbol} → {label(e.target)}
          </div>)}
        </details>
      </section>
    </>}
  </div>;
}
