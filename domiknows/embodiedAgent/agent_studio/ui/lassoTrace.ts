export type Model = {
  symbols: string[];
  initial: number[];
  emission: number[][];
  transition: number[][];
};
export type Word = { prefix: string[]; loop: string[]; accepting: number[]; extraSets?: number[][] };
export type Edge = {source: number; symbol: string; target: number};
export type Witness = {lead: number[]; cycle: number[]; phase: number};
export type Analysis = {accepted: boolean; start: number; edges: Edge[]; witnesses: Witness[]};

// Fold the entire active set independently of the representative run. The two
// periods can differ, especially when multiple branches remain alive.
export function timeline(word: Word, result: Analysis) {
  const {prefix, loop} = word;
  const seen = new Map<string, number>();
  const frames: {active:number[]; next:number[]; symbol:string; edges:Edge[]}[] = [];
  let active = [result.start];
  for (let i = 0; ; i++) {
    const phase = (i - prefix.length) % loop.length;
    if (i >= prefix.length) {
      const key = phase + "/" + active.join(",");
      const first = seen.get(key);
      if (first !== undefined) {
        return (step: number) => frames[step < first ? step : first + (step-first) % (i-first)];
      }
      seen.set(key, i);
    }
    const symbol = i < prefix.length ? prefix[i] : loop[phase];
    const edges = result.edges.filter(e => active.includes(e.source) && e.symbol === symbol);
    const next = [...new Set(edges.map(e => e.target))].sort((a,b) => a-b);
    frames.push({active, symbol, edges, next});
    active = next;
  }
}

export function witnessState(run: Witness | undefined, step: number) {
  if (!run) return undefined;
  const offset = step - (run.lead.length - 1);
  return offset < 0 ? run.lead[step] : run.cycle[offset % (run.cycle.length - 1)];
}
