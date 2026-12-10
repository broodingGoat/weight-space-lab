import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tool.core import atomic_json
from tool.validation import validate


class EvidenceValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.runs=Path(self.tmp.name)/'runs';self.runs.mkdir()
        self.ids={'paired_run':'a'*32,'adapter_run':'b'*32,'ablation_run':'c'*32,'trace_runs':['d'*32]}
        self.spec=Path(self.tmp.name)/'strategy.json';atomic_json(self.spec,self.ids)
        for key in ('paired_run','adapter_run','ablation_run'):(self.runs/self.ids[key]).mkdir()
        (self.runs/('d'*32)).mkdir()
        self.base={'input_token_ids':[1,2],'generated_token_ids':[3,4],'generation_profile_verified':True,
                   'rendered_prompt_sha256':'prompt','generation_config':{'do_sample':False},'versions':{},
                   'python':'test','gpu':'test','tokenizer_sha256':'tokenizer'}
        self.adapter={**self.base,'generated_token_ids':[5,6]}
        atomic_json(self.runs/self.ids['paired_run']/'base.json',self.base)
        atomic_json(self.runs/self.ids['paired_run']/'inherited.json',self.adapter)
        atomic_json(self.runs/self.ids['adapter_run']/'adapter.json',self.adapter)
        atomic_json(self.runs/self.ids['ablation_run']/'request.json',{'expected_full_adapter_token_ids':[5,6],'expected_base_token_ids':[3,4]})
        self.sweep={'status':'complete','scales_restored':True,'base_layers_bypassed':False,'weight_files_modified':False,
                    'controls':{'full':True,'off':True,'restored':True},'cases':[
                        {'id':'full','generated_token_ids':[5,6]}, {'id':'all_off','generated_token_ids':[3,4]},
                        {'id':'restored','generated_token_ids':[5,6]}]}
        atomic_json(self.runs/self.ids['ablation_run']/'ablation.json',self.sweep)
        self.trace={'status':'complete','scales_restored':True,'activation_patching':False,'weight_files_modified':False,
                    'controls':{k:{'passed':True} for k in ('unchanged_trace_matches_plain','candidate_trace_matches_plain','restored_matches_original')}}
        atomic_json(self.runs/('d'*32)/'trace.json',self.trace)
        entries=[]
        for run,case in ((self.ids['paired_run'],'base'),(self.ids['paired_run'],'inherited'),
                         (self.ids['adapter_run'],'adapter'),(self.ids['ablation_run'],'all_off'),
                         (self.ids['ablation_run'],'without_18_23')):
            entries.append({'run_id':run,'case_id':case,'score_id':case,'generation_profile_verified':True})
        self.report={'entries':entries,'scores':{e['score_id']:{'task_id':'dev','strict_pass':e['case_id']!='without_18_23',
                    'lenient_pass':True,'cases':[{'verdict':'passed'}],'test_sha256':'tests'} for e in entries}}
        atomic_json(self.runs/'offline-evaluation.json',self.report)
        self.gate=patch('tool.validation.verify',return_value={'verified':True});self.gate.start();self.addCleanup(self.gate.stop)

    def test_separates_format_failure_from_functional_success(self):
        result=validate(self.runs,self.spec)
        self.assertEqual(result['status'],'passed')
        case=next(x for x in result['outcomes'] if x['case_id']=='without_18_23')
        self.assertFalse(case['strict_pass']);self.assertTrue(case['lenient_pass'])
        self.assertFalse(result['generation_performed'])
        self.assertIn('one coding task',result['scope'])

    def test_control_label_cannot_hide_failed_token_restoration(self):
        self.sweep['cases'][-1]['generated_token_ids']=[999]
        atomic_json(self.runs/self.ids['ablation_run']/'ablation.json',self.sweep)
        result=validate(self.runs,self.spec)
        self.assertEqual(result['status'],'failed');self.assertFalse(result['checks']['restoration'])

    def test_missing_trace_control_or_changed_input_blocks_validation(self):
        self.trace['controls'].pop('restored_matches_original')
        atomic_json(self.runs/('d'*32)/'trace.json',self.trace)
        changed=copy.deepcopy(self.adapter);changed['input_token_ids']=[100]
        atomic_json(self.runs/self.ids['adapter_run']/'adapter.json',changed)
        result=validate(self.runs,self.spec)
        self.assertEqual(result['status'],'failed')
        self.assertFalse(result['checks']['adapter_matched_input_runtime'])
        self.assertFalse(result['checks']['trace_'+'d'*32])

    def test_missing_scored_case_blocks_validation(self):
        self.report['entries'].pop();atomic_json(self.runs/'offline-evaluation.json',self.report)
        result=validate(self.runs,self.spec)
        self.assertFalse(result['checks']['all_selected_outputs_scored'])
        self.assertEqual(result['status'],'failed')


if __name__=='__main__':unittest.main()
