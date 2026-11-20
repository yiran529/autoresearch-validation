"""Run real study planning/cache/selection with training as the external boundary."""
import copy
import json
import shutil
import tempfile
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from glval.common import ROOT, digest, read_json, write_json
from glval.results import report
from glval import study


class StudyIntegration(unittest.TestCase):
    def setUp(self):
        self.study_id='test-study-'+uuid.uuid4().hex[:10]
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix=self.study_id+'-inputs-')
        self.folder=Path(self.temp.name)
        self.data=self.folder/'data.txt';self.data.write_text('fixed tiny fixture')
        self.recipe={'schema_version':1,'id':'tiny-glue','workload':'glue','world_size':4,
            'compression_start_step':2,'evaluation_split':'validation','required_paths':[str(self.data)],
            'args':{'num_train_epochs':5,'gradient_accumulation_steps':1,'learning_rate':.02},
            'completion':{'status':'completed','completed_epochs':5,'expected_epochs':5},
            'metrics':['eval_accuracy']}
        self.benchmark={'id':'tiny','recipe':self.recipe,'methods':['dense'],
            'learning_rates':[.01,.02,.04],'lr_argument':'learning_rate','search_fraction':1,
            'direction':'max','score_metrics':['eval_accuracy']}
        self.config={'id':self.study_id,'search_seed':1243,'final_seeds':[1243,1244,1245],
            'benchmarks':[self.benchmark], 'execution':{'python':'/usr/bin/python3','tracking':{'mode':'disabled'}},
            'history':[], 'minimum_free_bytes':0}
        self.calls=[]

    def tearDown(self):
        for p in (ROOT/'runs').glob(self.study_id+'*'):
            if p.is_dir():shutil.rmtree(p)
        self.temp.cleanup()

    def plan(self):
        p=self.folder/'config.json';write_json(p,self.config)
        return Path(study.make_study(p)['run'])

    @staticmethod
    @contextmanager
    def lease(selection,count):
        assert count==4
        yield [{'uuid':'fake-'+str(i)} for i in range(4)]

    def execute(self,run,selection,execute,hardware_allocation):
        self.assertTrue(execute)
        run=Path(run);plan=read_json(run/'plan.json');job=plan['jobs'][0]
        self.calls.append((plan['recipe']['args']['learning_rate'],job['seed']))
        self.write_result(run)
        return report(run,plan)

    def write_result(self,run,score=None):
        plan=read_json(run/'plan.json');job=plan['jobs'][0];recipe=plan['recipe']
        output=run/job['output'];output.mkdir(parents=True)
        lr=recipe['args']['learning_rate']
        raw={**recipe['completion'],'completed_steps':100,'expected_steps':100,
             'eval_accuracy':{.01:.7,.02:.9,.04:.8,.005:.6,.08:.5}.get(lr,.1) if score is None else score}
        write_json(output/'all_results.json',raw)
        runtime=run/job['runtime'];metadata=read_json(runtime/'method.json')
        source=next(k for k in job['runtime_files'] if k.startswith('comm_hooks/') and k.endswith('.py'))
        for rank in range(4):
            write_json(output/f'runtime-rank-{rank}.json',{'method_id':job['method_id'],
                'hook_registrations':1,'hook_calls':100,'last_bucket_calls':100,
                'hook_source':source,'hook_sha256':job['runtime_files'][source],
                'parameters':{**metadata['parameters'],'start_compress_iter':recipe['compression_start_step']},
                'effective_state_configuration':{}})
        state=read_json(run/'state.json');state['status']='completed'
        state['jobs'][job['id']]={'status':'completed','returncode':0,'elapsed_seconds':1.}
        write_json(run/'state.json',state)

    def test_complete_study_reuses_winning_search_seed_and_runs_only_missing_seeds(self):
        run=self.plan()
        with patch('glval.runner.gpu_lease',self.lease),patch('glval.runner.run_plan',self.execute):
            result=study.run_study(run,'fake',True)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(self.calls,[(.01,1243),(.02,1243),(.04,1243),(.02,1244),(.02,1245)])
        state=read_json(run/'state.json')
        self.assertEqual(sum(t['status']=='reused' for t in state['trials'].values()),1)
        self.assertEqual(result['groups']['tiny/dense']['selected_lr'],.02)
        self.assertEqual(result['groups']['tiny/dense']['score']['n'],3)
        with self.assertRaises(ValueError):study.run_study(run,'fake',True)

    def test_frozen_input_change_blocks_execution_before_gpu_lease(self):
        run=self.plan();self.data.write_text('changed fixture')
        with patch('glval.runner.gpu_lease',side_effect=AssertionError('GPU must not be queried')):
            with self.assertRaisesRegex(ValueError,'input changed'):study.run_study(run,'fake',True)

    def test_reuse_rejects_actual_binding_or_runtime_config_tampering(self):
        from glval.plans import make_plan
        recipe=self.folder/'recipe.json';write_json(recipe,self.recipe)
        exp=self.folder/'exp.json';write_json(exp,{'schema_version':1,'id':self.study_id+'-history',
            'recipe':str(recipe),'methods':['dense'],'seeds':[1243],'execution':self.config['execution']})
        old=make_plan(exp);self.write_result(old)
        plan=read_json(old/'plan.json');job=plan['jobs'][0]
        hit,_=study.find_reuse(plan,job,[old/'plan.json'],self.config)
        self.assertIsNotNone(hit)
        state=read_json(old/'state.json');state['jobs'][job['id']].pop('returncode')
        write_json(old/'state.json',state)
        hit,rejected=study.find_reuse(plan,job,[old/'plan.json'],self.config)
        self.assertIsNone(hit)
        state['jobs'][job['id']]['returncode']=0;write_json(old/'state.json',state)
        rank=old/job['output']/'runtime-rank-0.json';data=read_json(rank)
        data['parameters']['start_compress_iter']=0;write_json(rank,data)
        hit,rejected=study.find_reuse(plan,job,[old/'plan.json'],self.config)
        self.assertIsNone(hit);self.assertIn('bound parameters',str(rejected))
        data['parameters']['start_compress_iter']=2;write_json(rank,data)
        method=old/job['runtime']/'method.json';metadata=read_json(method)
        metadata['parameters']['compress_rank']=999;write_json(method,metadata)
        hit,rejected=study.find_reuse(plan,job,[old/'plan.json'],self.config)
        self.assertIsNone(hit);self.assertIn('integrity mismatch',str(rejected))

    def test_infrastructure_failure_does_not_select_from_partial_grid(self):
        run=self.plan()
        def fail(*args,**kwargs):
            return {'jobs':[{'status':'failed','errors':['missing result']} ]}
        with patch('glval.runner.gpu_lease',self.lease),patch('glval.runner.run_plan',fail):
            with self.assertRaisesRegex(ValueError,'selection blocked'):study.run_study(run,'fake',True)
        state=read_json(run/'state.json')
        self.assertEqual(state['status'],'failed')
        self.assertNotIn('selected_lr',state['cells']['tiny/dense'])

    def test_nonfinite_candidate_is_recorded_without_blocking_valid_grid(self):
        run=self.plan()
        def execute(run,selection,execute,hardware_allocation):
            run=Path(run);plan=read_json(run/'plan.json');job=plan['jobs'][0]
            self.calls.append((plan['recipe']['args']['learning_rate'],job['seed']))
            self.write_result(run)
            if plan['recipe']['args']['learning_rate']==.01:
                p=run/job['output']/'all_results.json';raw=read_json(p);raw['eval_accuracy']=float('nan')
                p.write_text(json.dumps(raw))
                state=read_json(run/'state.json');state['jobs'][job['id']]['status']='failed'
                state['status']='partial_or_failed';write_json(run/'state.json',state)
            return report(run,plan)
        with patch('glval.runner.gpu_lease',self.lease),patch('glval.runner.run_plan',execute):
            result=study.run_study(run,'fake',True)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['counts']['diverged'],1)
        self.assertEqual(result['groups']['tiny/dense']['selected_lr'],.02)

    def test_boundary_winner_gets_exactly_one_outward_candidate(self):
        run=self.plan()
        def execute(run,selection,execute,hardware_allocation):
            run=Path(run);plan=read_json(run/'plan.json');lr=plan['recipe']['args']['learning_rate'];seed=plan['jobs'][0]['seed']
            self.calls.append((lr,seed));self.write_result(run,{.005:.99,.01:.95,.02:.9,.04:.8}[lr])
            return report(run,plan)
        with patch('glval.runner.gpu_lease',self.lease),patch('glval.runner.run_plan',execute):
            result=study.run_study(run,'fake',True)
        self.assertEqual([lr for lr,s in self.calls if s==1243],[.01,.02,.04,.005])
        self.assertEqual(result['groups']['tiny/dense']['selected_lr'],.005)
        self.assertFalse(result['groups']['tiny/dense']['selection']['optimum_bracketed'])

    def test_glue_equal_task_mean_is_computed_per_matched_seed(self):
        run=self.plan();payload=read_json(run/'study.json');state=read_json(run/'state.json')
        payload['config']['benchmarks']=[];payload['config']['method_labels']={'dense':'Dense'}
        for task in range(8):
            b=copy.deepcopy(self.benchmark);b['id']='task'+str(task)
            payload['config']['benchmarks'].append(b)
            cell={'status':'completed','selected_lr':.02,'final_trials':[]}
            state['cells'][b['id']+'/dense']=cell
            for seed,offset in [(1243,0),(1244,.01),(1245,.02)]:
                key=b['id']+'-'+str(seed);cell['final_trials'].append(key)
                state['trials'][key]={'status':'completed','seed':seed,'metrics':{'eval_accuracy':.5+task*.01+offset}}
        write_json(run/'study.json',payload);write_json(run/'state.json',state)
        result=study.study_report(run)['glue_equal_task_mean_x100']['Dense']
        self.assertAlmostEqual(result['per_seed']['1243'],53.5)
        self.assertAlmostEqual(result['mean'],54.5)
        self.assertAlmostEqual(result['sample_std'],1.)

    def test_campaign_manifest_reuse_is_read_only_and_requires_execution_review(self):
        from glval.plans import make_plan
        recipe=self.folder/'recipe.json';write_json(recipe,self.recipe)
        exp=self.folder/'exp.json';write_json(exp,{'schema_version':1,'id':self.study_id+'-history',
            'recipe':str(recipe),'methods':['dense'],'seeds':[1243],'execution':self.config['execution']})
        old=make_plan(exp);self.write_result(old)
        plan=read_json(old/'plan.json');job=plan['jobs'][0]
        output=old/job['output'];write_json(output/'process.json',{'returncode':0,'valid':True,'command':['/usr/bin/python3']})
        case={**job,'phase':'full','recipe':self.recipe,'runtime':str(old/job['runtime']),'output':str(output)}
        cases=self.folder/'cases.json';write_json(cases,{'cases':[case]})
        before=cases.read_bytes()
        hit,rejected=study.find_reuse(plan,job,[cases],self.config)
        self.assertIsNone(hit);self.assertIn('execution-protocol review',str(rejected))
        reviewed={**self.config,'case_history_reviews':{str(cases):{
            'execution':self.config['execution'],'reason':'Fixture execution identity verified'}}}
        hit,rejected=study.find_reuse(plan,job,[cases],reviewed)
        self.assertIsNotNone(hit,str(rejected))
        self.assertEqual(cases.read_bytes(),before)
