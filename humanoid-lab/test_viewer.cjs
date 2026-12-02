const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(__dirname+'/index.html','utf8');
const elements=new Map();
function el(){return {value:'',disabled:false,style:{},dataset:{},classList:{toggle(){}},children:[],append(...xs){this.children.push(...xs)},prepend(x){this.children.unshift(x)},scrollIntoView(){},textContent:''}}
for(const [,id] of html.matchAll(/id="([^"]+)"/g))elements.set(id,el());
let state={active:false,phase:'idle',history:[],scenes:[{id:'box',label:'Box',prompt:'Walk to the table and pick up the box'}],setup:{busy:false,prepared:false,message:'Connect accounts'}};
let access={ready:false,modal:true,huggingface:false,message:'Connect Hugging Face',setup:state.setup};
const calls=[];
const context={document:{getElementById(id){assert(elements.has(id),id);return elements.get(id)},createElement:el,createTextNode:t=>({textContent:t})},fetch:async(path,opt)=>{calls.push({path,opt});return{ok:true,json:async()=>path==='/api/state'?state:path==='/api/access'?access:{connected:true,message:'Connected'}}},setInterval(){},Date,console,EventSource:class{}};
vm.createContext(context);vm.runInContext(html.match(/<script>([\s\S]*)<\/script>/)[1],context);
(async()=>{
await new Promise(setImmediate);
assert(elements.get('startSession').disabled);assert(elements.get('prepareEnv').disabled);
access={...access,ready:true,huggingface:true};await vm.runInContext('checkAccess()',context);
assert(elements.get('startSession').disabled);assert(!elements.get('prepareEnv').disabled);
vm.runInContext('apply({setup:{busy:false,prepared:true,message:"Prepared"}})',context);
assert(!elements.get('startSession').disabled);
vm.runInContext('apply({active:true,phase:"ready",session_ready:true,world_loaded:true})',context);
assert(elements.get('startSession').disabled);assert(elements.get('prepareEnv').disabled);assert(!elements.get('run').disabled);
vm.runInContext('apply({active:false,phase:"idle"})',context);
elements.get('hfToken').value='hf_fake-unit-test';await elements.get('connectHf').onclick();assert.equal(elements.get('hfToken').value,'');
assert(calls.some(c=>c.path==='/api/access/huggingface'));
console.log('Viewer setup gates, session controls and token clearing passed');
})().catch(e=>{console.error(e);process.exitCode=1});
