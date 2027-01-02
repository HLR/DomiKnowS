// The same comparison may be split across workers by seed. Join by
// domain/task/seed rather than by completion order or episode index.
export function livenessResults(jobs:any[]) {
  const expected = new Set<string>();
  const pairs = new Map<string,any>();
  const key = (t:any,seed:number)=>JSON.stringify([t.domain,t.task,seed]);
  let configuration:string|undefined;
  for (const job of jobs) {
    const suite = job.spec.samples[0];
    const group = suite.liveness ? "on" : "off";
    const config = JSON.stringify([job.spec.host, job.spec.args, suite.tasks, suite.verify_guard, suite.virtualhome_root]);
    if (!suite.constraints || typeof suite.liveness !== "boolean" || suite.liveness !== suite.replanning ||
        (configuration !== undefined && config !== configuration))
      return {error:"Checkpoint, task or planning settings do not match."};
    configuration = config;
    const assigned = new Set<string>();
    for (const task of suite.tasks)
      for (const seed of suite.seeds) {
        assigned.add(key(task,seed));
        expected.add(key(task,seed));
      }
    for (const event of job.events) {
      if (event.kind !== "episode") continue;
      const id = key(event,event.seed);
      const row = pairs.get(id) || {domain:event.domain,task:event.task,seed:event.seed};
      if (row[group] || !assigned.has(id)) return {error:"Duplicate or unexpected episode in comparison."};
      row[group] = event;
      pairs.set(id,row);
    }
  }
  const matched = [...pairs.values()].filter(r=>r.on && r.off);
  const success = (e:any)=>Number(e.outcome==="success");
  function counts(rows:any[]) {
    const sum = (fn:(r:any)=>number)=>rows.reduce((n,r)=>n+fn(r),0);
    return {n:rows.length,on:sum(r=>success(r.on)),off:sum(r=>success(r.off)),
      wins:sum(r=>Number(success(r.on)>success(r.off))),
      losses:sum(r=>Number(success(r.on)<success(r.off))),
      errors:sum(r=>Number(r.on.outcome==="error")+Number(r.off.outcome==="error")),
      replans:sum(r=>r.on.replans || 0)};
  }
  return {expected:expected.size, matched, counts};
}
