import React, {useEffect, useState} from "react";

type Input = {symbols:string[]; prefix:string[]; loop:string[]};
type State = {pending:string[]; owed:string[]; accepting:boolean; targets:Record<string,number|null>};
type Result = {states:State[]; trace:{state:number;symbol:string}[]; entry:number|null; accepted:boolean};
export type Rule = {name:string; formula:string};

export function RuleFields({rules, change, children}: {
  rules:Rule[]; change:(rules:Rule[])=>void; children:React.ReactNode
}) {
  return <>
    {rules.map((r,i)=>{
      const set=(x:Partial<Rule>)=>change(rules.map((old,j)=>j===i?{...old,...x}:old));
      return <div className="ruleRow" key={i}>
        <input aria-label={`Rule ${i+1} name`} value={r.name} onChange={e=>set({name:e.target.value})}/>
        <input aria-label={`Rule ${i+1} formula`} value={r.formula} onChange={e=>set({formula:e.target.value})}/>
        <button aria-label={`Remove rule ${i+1}`} disabled={rules.length===1}
          onClick={()=>change(rules.filter((_,j)=>i!==j))}>×</button>
      </div>
    })}
    <div className="row">
      <button disabled={rules.length>=10} onClick={()=>change([...rules,{name:"rule"+(rules.length+1),formula:""}])}>+ Add rule</button>
      {children}
    </div>
  </>;
}
type Config = {rules:Rule[]; evidence:string; prefix:string[]; loop:string[]};

const delivery = {symbols:["pick","release","inspect"],prefix:["pick"],loop:["release","inspect","pick"]};
function example(input:Input, builtin:boolean):Config {
  const predicate = input.symbols.map((x,i) => /^[a-zA-Z0-9_]{1,36}$/.test(x) ? "did_"+x : "event_"+i);
  const eventMap = Object.fromEntries(input.symbols.map((x,i) => [
    x,Object.fromEntries(predicate.map((p,j)=>[p,i===j]))
  ]));
  const recurring = predicate[input.symbols.indexOf(input.loop[0])];
  const rules = builtin ? [
    {name:"unload",formula:"responseL(did_pick('op'), did_release('op'))"},
    {name:"inspection",formula:"recursL(did_inspect('op'))"},
  ] : [{name:"repeat",formula:`recursL(${recurring}('op'))`}];
  return {prefix:input.prefix,loop:input.loop,rules,evidence:JSON.stringify(eventMap,null,2)};
}

function request(c:Config) {
  const events = JSON.parse(c.evidence);
  if (!events || typeof events !== "object" || Array.isArray(events) || !Object.keys(events).length)
    throw Error("Provide an event map with at least one symbol.");
  const rules = Object.fromEntries(c.rules.map(r=>[r.name.trim(),r.formula.trim()]));
  if (Object.keys(rules).length !== c.rules.length) throw Error("Give each rule a distinct name.");
  if (!c.loop.length) throw Error("Add a symbol to the repeating loop.");
  return {events,rules,loop:c.loop,prefix:c.prefix};
}

const list = (items:string[])=>items.join(", ") || "none";
const stateName = (i:number|null)=>i===null?"Blocked":"B"+i;

function Monitor({states,current,symbol,cycle}:{states:State[];current:number;symbol:string;cycle:Set<number>}) {
  const id = React.useId().replaceAll(":","");
  const targets = states[current].targets;
  const groups = new Map<number|null,string[]>();
  for (const [action,to] of Object.entries(targets))
    groups.set(to,[...groups.get(to) || [],action]);
  const height = Math.max(135,groups.size*66+12);
  const node = (n:number|null,x:number,y:number,active:boolean)=>{
    const blocked=n===null;
    const line=blocked?"#ab443a":active?"#05786d":"#90a6b8";
    return <g transform={`translate(${x},${y})`}>
      <circle r="25" fill={blocked?"#fff0ee":active?"#d8f6ea":"#f3f7fa"} stroke={line} strokeWidth="2"/>
      {!blocked && states[n].accepting && <circle r="20" fill="none" stroke="#6743b7" strokeWidth="2"/>}
      <text y="4" fontSize={blocked?10:13}>{stateName(n)}</text>
    </g>;
  };
  return <svg viewBox={`0 0 442 ${height}`} role="img" aria-label="Compiled Büchi transitions">
    <defs>
      {["#8b9fad","#6743b7","#ab443a"].map((c,i)=><marker key={c} id={id+i} markerWidth="7" markerHeight="7"
        refX="6" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0L6 3L0 6Z" fill={c}/></marker>)}
    </defs>
    {[...groups].map(([to,actions],i)=>{
      const y=(i+.5)*height/groups.size, chosen=actions.includes(symbol);
      const color=to===null?2:chosen?1:0;
      const title=actions.join(" · ");
      return <g key={String(to)}>
        <title>{stateName(current)} → {title} → {stateName(to)}</title>
        <path d={`M68 ${height/2} Q110 ${y} 155 ${y} H369`} markerEnd={`url(#${id+color})`}
          stroke={["#8b9fad","#6743b7","#ab443a"][color]} strokeWidth={chosen?3.5:1.6}
          strokeDasharray={to===null?"5 3":undefined} fill="none"/>
        <text x="250" y={y-8} fontSize={title.length>25?10:12}>{title.length>36?(chosen?symbol:actions[0])+" +"+(actions.length-1):title}</text>
        {to!==null && cycle.has(to) && <text x="250" y={y+16} fontSize="11">On cycle</text>}
        {node(to,396,y,chosen)}
      </g>
    })}
    {node(current,42,height/2,true)}
  </svg>;
}

function Playback({data,c,step,go,playing,play}:{
  data:Result;c:Config;step:number;go:(n:number)=>void;playing:boolean;play:(b:boolean)=>void
}) {
  const {states,entry,trace,accepted}=data;
  const period=entry===null?0:trace.length-entry;
  const index=entry!==null && step>=entry ? entry+(step-entry)%period : step;
  const frame=trace[index];
  const state=states[frame.state], next=state.targets[frame.symbol];
  const cycle=entry===null?[]:trace.slice(entry);
  const cycleIds=new Set(cycle.map(x=>x.state));
  const phase=(i:number)=>(i-c.prefix.length)%c.loop.length;
  const offset=step-c.prefix.length;
  const symbols=Object.keys(states[0].targets);
  return <>
    <section>
      <div className="row">
        <h3 className={accepted?"yes":"no"}>{accepted?"Accepted":"Rejected"} · infinite word</h3>
        <button onClick={()=>go(0)}>Reset</button><button disabled={!step} onClick={()=>go(step-1)}>Back</button>
        <button disabled={next===null} onClick={()=>play(!playing)}>{playing?"Pause":"Play"}</button>
        <button className="primary" disabled={next===null} onClick={()=>go(step+1)}>Next step →</button>
      </div>
      <div className="row" role="status">
        <b>Step {step} · {offset<0?"Prefix":`Loop ${1+Math.floor(offset/c.loop.length)} · position ${phase(step)+1}`}</b>
        <strong>{stateName(frame.state)} → {frame.symbol} → {stateName(next)}</strong>
      </div>
      <div className="monitorGrid">
        <Monitor states={states} current={frame.state} symbol={frame.symbol} cycle={cycleIds}/>
        <div className="obligations">
          <h3>{stateName(frame.state)} · {state.accepting?"Accepting state":"Nonaccepting state"}</h3>
          <p>Pending now</p><b data-testid="pending">{list(state.pending)}</b>
          <p>Owed this round</p><b data-testid="owed">{list(state.owed)}</b>
          {next===null ? <p className="no">No legal transition for {frame.symbol}. The run ends here.</p> :
            <><p>After {frame.symbol}</p><div>Pending · {list(states[next].pending)}</div><div>Owed · {list(states[next].owed)}</div></>}
        </div>
      </div>
      <p>Double rings mark accepting states. Purple follows the selected event. Owed rules track response and recurrence checks for the current round.</p>
    </section>
    <section>
      <div className="row"><h3>{accepted?"Accepting cycle":entry===null?"Blocked transition":"Nonaccepting cycle"}</h3>
        <button onClick={()=>go(entry??trace.length-1)}>{entry===null?"Jump to violation":"Jump to cycle"}</button>
      </div>
      {entry===null ? <p>Step {trace.length-1} · {stateName(trace.at(-1)!.state)} has no transition on {trace.at(-1)!.symbol}.</p> : <>
        <p>Entry at step {entry} · {period} transitions · {accepted?"An accepting state recurs.":"The loop never reaches an accepting state again."}</p>
        <div className="cyclePath">
          {cycle.map((x,i)=><React.Fragment key={i}>
            <button onClick={()=>go(entry+i)} className={(states[x.state].accepting?"final ":"")+(index===entry+i?"current":"")}>
              B{x.state} · {phase(entry+i)+1}
            </button><span>{x.symbol} →</span>
          </React.Fragment>)}
          <b>↻ B{cycle[0].state} · {phase(entry)+1}</b>
        </div>
        <p>Each node shows the state and next loop position. Select a node to inspect its obligations.</p>
      </>}
    </section>
    <section className="monitorTable">
      <h3>Compiled automaton · {states.length} reachable states</h3>
      <p>B0 is initial. ◎ marks accepting states. A dash means blocked.</p>
      <table><thead><tr><th>State</th><th>Pending</th><th>Owed</th>{symbols.map(s=><th key={s}>{s}</th>)}</tr></thead>
        <tbody>{states.map((s,i)=><tr key={i} className={i===frame.state?"active":""}>
          <th>{s.accepting?"◎ ":""}B{i}</th><td>{list(s.pending)}</td><td>{list(s.owed)}</td>
          {symbols.map(x=><td key={x} className={i===frame.state && x===frame.symbol?"selected":""}>
            {s.targets[x]===null?"—":stateName(s.targets[x])}
          </td>)}
        </tr>)}</tbody>
      </table>
    </section>
  </>;
}

export function TemporalRules({api,imported}:{api:(path:string,body:any)=>Promise<Result>; imported?:Input}) {
  const [config,update]=useState(()=>example(imported??delivery,!imported));
  const [data,show]=useState<Result>();
  const [error,warn]=useState("");
  const [step,seek]=useState(0);
  const [playing,play]=useState(false);
  const [revision,retry]=useState(0);
  const go=(n:number)=>{play(false);seek(n)};
  const change=(x:Partial<Config>)=>{go(0);show(undefined);warn("");update({...config,...x})};
  useEffect(()=>{
    let current=true;
    const timer=setTimeout(async()=>{
      try {
        const result=await api("lasso/temporal",request(config));
        if(current)show(result);
      } catch(e) {if(current)warn(String(e))}
    },400);
    return ()=>{current=false;clearTimeout(timer)};
  },[config,api,revision]);
  useEffect(()=>{
    if(!playing || !data)return;
    const timer=setInterval(()=>seek(i=>data.entry===null?Math.min(data.trace.length-1,i+1):i+1),1100);
    return ()=>clearInterval(timer);
  },[playing,data]);
  useEffect(()=>{
    if(data?.entry===null && step>=data.trace.length-1)play(false);
  },[data,step]);
  let symbols:string[]=[];
  try {symbols=Object.keys(JSON.parse(config.evidence))} catch { /* shown by request */ }
  function strip(part:"prefix"|"loop"){
    const values=config[part],prefix=part==="prefix";
    const position=prefix?step:step<config.prefix.length?-1:(step-config.prefix.length)%values.length;
    return <div className="wordStrip">
      <strong>{prefix?"Prefix":"Loop ↻"}</strong>
      {!values.length && <span>{prefix?"ε · empty":"Empty"}</span>}
      {values.map((s,i)=><button key={i} className={position===i?"current":""} disabled={!data || (data.entry===null && (prefix?i:config.prefix.length+i)>=data.trace.length)}
        onClick={()=>go(prefix?i:config.prefix.length+i)}>{s}</button>)}
      <select aria-label={"Append to "+part} value="" disabled={values.length>=(prefix?24:12)}
        onChange={e=>change({[part]:[...values,e.target.value]})}>
        <option value="" disabled>+ Add</option>{symbols.map(x=><option key={x}>{x}</option>)}
      </select>
      <button disabled={!values.length} aria-label={"Remove last "+part+" symbol"} onClick={()=>change({[part]:values.slice(0,-1)})}>⌫</button>
    </div>;
  }
  return <div className="lasso temporal">
    <section>
      <div className="row"><h2>Temporal rules → Büchi</h2>
        <button onClick={()=>change(example(delivery,true))}>Delivery example</button>
        {imported && <button onClick={()=>change(example(imported,false))}>Restore imported word</button>}
      </div>
      <p>Rules are conjoined and recompile after each edit. The prefix runs once and the loop repeats forever. Acceptance here uses event evidence only.</p>
      <RuleFields rules={config.rules} change={rules=>change({rules})}>
        <button onClick={()=>{go(0);show(undefined);warn("");retry(revision+1)}}>Compile rules</button>
      </RuleFields>
      <details><summary>Event evidence and formula guide</summary>
        <p>Each symbol maps to Boolean predicate values. Use alwaysL, eventuallyL, recursL, responseL, nextL or untilL with unary DomiKnowS predicates. For example, nextL(a('op'), b('op')) requires b immediately after every a.</p>
        <textarea rows={9} aria-label="Event evidence" value={config.evidence} onChange={e=>change({evidence:e.target.value})}/>
      </details>
      {strip("prefix")}{strip("loop")}
    </section>
    {error?<p role="alert">{error}</p>:data?<Playback {...{data,c:config,step,go,playing,play}}/>:<p role="status">Compiling temporal rules…</p>}
  </div>;
}
