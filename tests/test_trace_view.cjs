// DOM-level rendering checks, not a real-browser layout or interaction test.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
class Element {
  constructor(tag = 'div') { this.tagName = tag; this.children = []; this.style = {}; this.dataset = {}; this.events = {}; this.hidden = false; this.textContent = ''; this.classList = {add() {}, toggle() {}}; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = items; }
  setAttribute(name, value) { this[name] = value; }
  addEventListener(name, fn) { this.events[name] = fn; }
}
const html = fs.readFileSync('tool/web/index.html', 'utf8');
const nodes = new Map([...html.matchAll(/id="([\w-]+)"/g)].map(m => [m[1], new Element()]));
const document = {getElementById(id) { assert(nodes.has(id), `Missing element ${id}`); return nodes.get(id); },
  querySelector() { return {content: 'test'}; }, createElement(tag) { return new Element(tag); }, addEventListener() {}};
let source = fs.readFileSync('tool/web/app.js', 'utf8');
source = source.slice(0, source.lastIndexOf('guarded(async () => { await loadConfig();'));
const context = vm.createContext({document, window: {addEventListener() {}}, setTimeout, setInterval, console});
vm.runInContext(source, context);
const trace = JSON.parse(fs.readFileSync('measurements/activation-prompt-comparison.json', 'utf8'));
context.example = {kind: 'trace', trace};
vm.runInContext('renderTrace(example)', context);
assert.equal(nodes.get('trace-results').hidden, false);
assert.equal(nodes.get('trace-heat-body').children.length, 33);
assert.equal(nodes.get('trace-tokens').children.length, 8);
assert(nodes.get('trace-probabilities').children.length >= 10);
assert(nodes.get('trace-controls').textContent.includes('passed'));
const firstCell = nodes.get('trace-heat-body').children[0].children[1].children[0];
firstCell.events.click();
assert(nodes.get('trace-detail').textContent.includes('relative L2'));
context.failed = {kind: 'trace', trace: {...trace, status: 'failed'}};
vm.runInContext('renderTrace(failed)', context);
assert.equal(nodes.get('trace-heat-body').children.length, 0);
context.pending = {kind: 'trace'};
vm.runInContext('renderTrace(pending)', context);
assert(nodes.get('trace-state').textContent.includes('Preparing'));
console.log('Trace DOM checks passed: measured rows, token labels, details, probabilities; failed/pending results hidden.');

context.validation = {generation_gate: {verified: false, error: 'Score new responses'}, saved_evidence: {
  status: 'passed', scope: 'One coding task', checks: {restoration: true},
  outcomes: [{case_id: 'without_18_23', strict_pass: false, lenient_pass: true, passed_cases: 6, executed_cases: 6}]
}};
vm.runInContext('renderValidation(validation)', context);
assert(nodes.get('validation-gate').textContent.includes('Generation blocked'));
const validationCells = nodes.get('validation-outcomes').children[0].children;
assert.equal(validationCells[1].textContent, 'false');
assert.equal(validationCells[2].textContent, 'true');
assert.equal(validationCells[3].textContent, '6 / 6');
console.log('Validation DOM checks passed: stale gate and strict/lenient outcomes shown separately.');
context.loopExample = {id:'loop-fixture',kind:'persistent-edit-experiment',status:'running',active_run_id:'loop-fixture',
 edit_manifest:{selected_tensor_count:42,changed_nonzero_elements:3735552,edited_weight_sha256:'edited',source_weight_sha256:'original'},
 experiment_plan:{tasks:[{id:'coding-01',task:{title:'add'}}],new_generations:240,edited_adapter_path:'weights/first'},
 experiment:{best_candidate_id:'scale-0p25',best_adapter_path:'weights/best',controls:{},cells:[],ledger:[{
 stage:'2-strength',candidate_id:'scale-0p25',tuning:[3,2],check:[2,1],fraction_of_adapter_retained:.8,accepted:true,category:'programmed_edit'}]}};
vm.runInContext('renderExperiment(loopExample)',context);
assert.equal(nodes.get('edit-ledger').children.length,1);
assert(nodes.get('edit-ledger').children[0].children[2].textContent.includes('3 / 6'));
assert(nodes.get('edit-ledger').children[0].children[7].textContent.includes('Selected by'));
assert(nodes.get('edit-artifact').textContent.includes('no adapter file'));
console.log('Loop ledger DOM checks passed: candidate, tuning/check scores, retained energy and saved artifact.');

const baseline={candidate_id:'checkpoint-21',category:'checkpoint_rollback',tuning:[6,0],check:[4,0],accepted:true,adapter_path:'weights/checkpoint-21',weight_sha256:'checkpoint',fraction_of_adapter_retained:.65};
const half={candidate_id:'scale-0p5',category:'programmed_edit',tuning:[6,0],check:[5,0],accepted:false,adapter_path:'weights/half',weight_sha256:'half-sha',fraction_of_adapter_retained:.88,
 spec:{operator:'scale_lora_B',parent:'final',layers:[18,19,20,21,22,23],projections:['down_proj'],multiplier:.5}};
context.loopExample.experiment={...context.loopExample.experiment,best_candidate_id:'checkpoint-21',ledger:[baseline,half],tuning_ids:['coding-01'],check_ids:[]};
context.loopExample.status='complete';context.loopExample.active_run_id=null;
vm.runInContext('renderExperiment(loopExample)',context);
nodes.get('edit-ledger').children[1].children[0].children[0].events.click();
assert.equal(nodes.get('edit-artifact').textContent,'weights/half');
assert(nodes.get('edit-identity').textContent.includes('half-sha'));
assert(nodes.get('edit-change').textContent.includes('×0.5'));
assert.equal(nodes.get('edit-parent').textContent,'final');
assert(nodes.get('edit-decision').textContent.includes('check-only gains'));
assert.equal(nodes.get('candidate-trace-preview').disabled,false);
assert(nodes.get('edit-controls').textContent.includes('pending'));
context.responseExample={task_id:'coding-01',task:{title:'add',implementation_task:'Write add in one Python fence',constraints:[]},partition:'tuning',evaluation:'Saved results',variants:[{
 candidate_id:'scale-0p5',raw_response:'def add(a,b): return a+b',code:'def add(a,b): return a+b',functional_pass:true,format_pass:false,strict_pass:false,
 format_reason:'Missing Python fence',cases:[{index:0,verdict:'passed',actual:{status:'returned',value:['int',5]}}],unmeasured_constraints:[],provenance:{},score_file_sha256:'score'}]};
vm.runInContext('renderTaskComparison(responseExample)',context);
const article=nodes.get('edit-response').children[0];
assert.equal(article.children[1].children[0].textContent,'Functional: PASS');
assert.equal(article.children[1].children[1].textContent,'Format: FAIL');
assert.equal(article.children[1].children[2].textContent,'Strict combined: FAIL');
assert.equal(vm.runInContext("typedValue(['dict',[[['int',1],['str','a']]]])",context),'{1: "a"}');
assert.equal(vm.runInContext("typedValue(['dict',[[['str','1'],['str','a']]]])",context),'{"1": "a"}');
console.log('Candidate inspection checks passed: selected artifact/spec/hash/parent stay aligned; selection and formatting failures explained.');

context.externalCandidate={...half,candidate_id:'programmer-001',spec:{operator:'external_python',parent:'final',layers:[18,23],projections:['down_proj']}};
context.loopExample.experiment={...context.loopExample.experiment,focus_candidate_id:'programmer-001',verification_candidate_id:'programmer-001',ledger:[baseline,half,context.externalCandidate],programmer:{model:'gpt-6-astra',reasoning_effort:'max',session_id:'trial',write_scope:'LoRA A/B',api_turns:[{status:'completed'}],programs:[{turn:'turn-003',program_sha256:'abc',code:'print("<script>data</script>")',execution:{status:'completed',stdout:'measured weights',stderr:''}}]}};
vm.runInContext('inspectedEditCandidate = null; renderExperiment(loopExample)',context);
assert.equal(nodes.get('programmer-evidence').hidden,false);
assert(nodes.get('edit-change').textContent.includes('Model-generated Python'));
assert(nodes.get('programmer-status').textContent.includes('gpt-6-astra'));
assert.equal(nodes.get('programmer-programs').children[0].children[1].textContent,'print("<script>data</script>")');
assert(nodes.get('programmer-programs').children[0].children[2].textContent.includes('measured weights'));
context.loopExample.experiment.programmer.evidence_note='Prior Astra work reused; this composition makes no new API call.';
vm.runInContext('renderExperiment(loopExample)',context);
assert(nodes.get('programmer-scope').textContent.includes('composition makes no new API call'));
assert(vm.runInContext("decisionReason({candidate_id:'combined',tuning:[6,0],check:[4,0]}, {best_candidate_id:'half',ledger:[{candidate_id:'half',accepted:true,tuning:[6,0],check:[5,0]},{candidate_id:'combined'}]})",context).includes('check confirmation regressed'));
console.log('Programmer evidence checks passed: code remains text, actual execution output and model identity visible.');
context.formatFixture={id:'format-fixture',kind:'format-localization',status:'complete',format_plan:{candidate_id:'scale-0p5',weight_sha256:'baseline-sha',selection:'tuning only'},localization:{identity_audit:{all_12_prompts_match_saved:true},controls:{restored:{passed:true}},layer_screen:[{layer:7,operation:'adapter_off',mean_log_odds_gain:1.2,fence_first_argmax_count:2,tasks:6}],projection_screen:[{layer:7,scope:'all',projections:['down_proj'],mean_log_odds_gain:1.3,fence_first_argmax_count:3,tasks:6}],generation_results:[{id:'layer-7-down_proj-off',partition:'tuning',counts:{functional:6,format:2,strict:2,tasks:6}}],interpretation:'Compensation, not a fault attribution'}};
vm.runInContext('renderFormatLocalization(formatFixture)',context);
assert.equal(nodes.get('format-localization').hidden,false);
assert.equal(nodes.get('format-layers').children.length,1);
assert.equal(nodes.get('format-projections').children[0].children[1].textContent,'down_proj');
assert.equal(nodes.get('format-generations').children[0].children[2].textContent,'6 / 6');
assert.equal(nodes.get('format-generations').children[0].children[3].textContent,'2 / 6');
assert.equal(nodes.get('format-generations').children[0].children[4].textContent,'2 / 6');
assert(nodes.get('format-identity').textContent.includes('baseline-sha'));
assert(nodes.get('format-controls').textContent.includes('1/1'));
assert.equal(nodes.get('format-start').disabled,true);
console.log('Format localization DOM checks passed: identity, projection scope and function/format/strict remain distinct.');
context.formatFixture.format_handoff={scope:'Tuning only; no check outcomes',turns:[{turn:'turn-001',model:'gpt-6-astra',status:'completed',code:'<script>plain text</script>'}]};
vm.runInContext('renderFormatLocalization(formatFixture)',context);
assert.equal(nodes.get('format-handoff').hidden,false);
assert(nodes.get('format-handoff-status').textContent.includes('gpt-6-astra'));
assert(nodes.get('format-handoff-evidence').textContent.includes('<script>plain text</script>'));
assert.equal(nodes.get('format-handoff-evidence').children.length,0);
console.log('Format programmer handoff DOM checks passed: actual provider identity and code displayed as text.');
context.repairFixture={id:'repair-source',kind:'persistent-edit-experiment',experiment_plan:{tasks:Array(12).fill({})},experiment:{ledger:[
{candidate_id:'base',category:'base_anchor',tuning:[6,6],check:[6,6]},
{candidate_id:'final',category:'checkpoint_rollback',tuning:[2,0],check:[1,0]},
{candidate_id:'scale-0p5',category:'programmed_edit',tuning:[6,0],check:[5,0]},
{candidate_id:'programmer-001',category:'programmed_edit',tuning:[5,0],check:[4,0]},
{candidate_id:'half-plus-astra',category:'programmed_edit',tuning:[6,0],check:[4,0]}]}};
context.formatFixture.parent_run_id='repair-source';
vm.runInContext('renderRepairContext(formatFixture,repairFixture)',context);
assert.equal(nodes.get('workspace-title').textContent,'Model repair');
assert.equal(nodes.get('repair-context').hidden,false);
assert.equal(nodes.get('repair-ledger').children.length,5);
assert(nodes.get('repair-summary').textContent.includes('Previous half-strength edit · 11 / 12'));
assert(nodes.get('repair-phase').textContent.includes('repair-source'));
assert.equal(nodes.get('repair-ledger').children[2].children[1].textContent,'11 / 12');
assert.equal(nodes.get('repair-ledger').children[3].children[1].textContent,'9 / 12');
assert.equal(vm.runInContext("initialRun([{id:'new-format',kind:'format-localization'},{id:'saved-repair',kind:'persistent-edit-experiment'}],null)",context),'saved-repair');
assert.equal(vm.runInContext("initialRun([{id:'saved-repair',kind:'persistent-edit-experiment'}],'active-format')",context),'active-format');
vm.runInContext('renderRepairContext(repairFixture,repairFixture)',context);
assert.equal(nodes.get('repair-ledger').children.length,5);
console.log('Repair workspace checks passed: functional results persist across investigations; default opens functional ledger; active jobs remain visible.');
context.formatFixture.format_handoff.edit_experiment_id='c'.repeat(32);
vm.runInContext('renderFormatLocalization(formatFixture)',context);
assert.equal(nodes.get('format-open-edit').hidden,false);
console.log('Format investigation links to its saved persistent-edit experiment.');
