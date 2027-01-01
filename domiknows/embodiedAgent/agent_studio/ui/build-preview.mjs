import {build} from "esbuild";
import {readFileSync} from "node:fs";
const source = JSON.parse(readFileSync("../../rdfsharp.json","utf8"))["decision.cjs"];
await build({
  entryPoints:["preview.ts"],outfile:"dist/preview.js",bundle:true,minify:true,
  plugins:[{name:"rdfsharp",setup(api){
    api.onResolve({filter:/decision\.cjs$/},()=>({path:"decision.cjs",namespace:"rdfsharp"}));
    api.onLoad({filter:/.*/,namespace:"rdfsharp"},()=>({contents:source,loader:"js"}));
  }}]
});
