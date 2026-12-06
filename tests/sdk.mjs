import OpenAI from '../apps/web/node_modules/openai/index.mjs';
import assert from 'node:assert/strict';
const client=new OpenAI({baseURL:process.env.LF_TEST_URL+'/v1',apiKey:process.env.LF_TEST_KEY});
const args={model:'equipment-intake:staging',messages:[{role:'user',content:'What is the standard notice window?'}]};
assert.match((await client.chat.completions.create(args)).choices[0].message.content,/30/);
let text='';for await (const item of await client.chat.completions.create({...args,stream:true})) text+=item.choices[0].delta.content||'';
assert.match(text,/30/);
const tools=[{type:'function',function:{name:'get_portal_outage',parameters:{type:'object',properties:{case_id:{type:'string'}},required:['case_id'],additionalProperties:false}}}];
const messages=[{role:'user',content:'Does C-1042 go to standard intake?'}];
let fn='',callId='';
for await(const item of await client.chat.completions.create({...args,messages,tools,stream:true})){const c=item.choices[0].delta.tool_calls?.[0];if(c){fn+=c.function?.arguments||'';callId=c.id||callId;}}
assert.equal(JSON.parse(fn).case_id,'C-1042');
messages.push({role:'assistant',content:null,tool_calls:[{id:callId,type:'function',function:{name:'get_portal_outage',arguments:fn}}]});
messages.push({role:'tool',tool_call_id:callId,content:'{"verified_outage":true}'});
const result=await client.chat.completions.create({...args,messages,tools});
assert.ok(!result.choices[0].message.content.includes('Route: standard'));
console.log('JavaScript SDK verified: chat, stream, streamed tool arguments and authoritative-result validation.');
