"""Execution-only equivalence must never weaken scientific cache identity."""
import copy
import unittest
from glval import study
from glval.common import ROOT,read_json,digest,file_hash


class QualityMethodReuse(unittest.TestCase):
    def setUp(self):
        old=read_json(ROOT/'methods/powersgd-paper-r32/method.json')
        new=read_json(ROOT/'methods/powersgd-r32-graph-v1/method.json')
        self.old={'method_id':old['id'],'method_hash':digest(old),'seed':1243}
        self.new={'method_id':new['id'],'method_hash':digest(new),'seed':1243}
        evidence=ROOT/'diagnostics/powersgd-speed-20261118/distributed-hook-check.json'
        self.entry={'from_method':old['id'],'to_method':new['id'],'from_method_hash':digest(old),'to_method_hash':digest(new),
                    'workload':'llama','dtype':'bfloat16','quality_only':True,
                    'evidence_files':{str(evidence):file_hash(evidence),str(ROOT/'diagnostics/powersgd-speed-20261118/review.json'):file_hash(ROOT/'diagnostics/powersgd-speed-20261118/review.json')},'reason':'Verified graph replay of original operations'}
        self.config={'quality_method_equivalences':[self.entry]}
        self.recipe={'workload':'llama','args':{'dtype':'bfloat16'}}

    def test_original_quality_can_match_graph_only_with_explicit_review(self):
        self.assertFalse(study.quality_method_match(self.old,self.new,self.recipe,{}))
        self.assertTrue(study.quality_method_match(self.old,self.new,self.recipe,self.config))

    def test_hash_dtype_workload_timing_and_direction_are_fail_closed(self):
        for recipe in [{**self.recipe,'kind':'timing'},{'workload':'glue','args':{'dtype':'float32'}},
                       {'workload':'llama','args':{'dtype':'float32'}}]:
            self.assertFalse(study.quality_method_match(self.old,self.new,recipe,self.config))
        self.assertFalse(study.quality_method_match({**self.old,'method_hash':'changed'},self.new,self.recipe,self.config))
        self.assertFalse(study.quality_method_match(self.old,{**self.new,'method_hash':'changed'},self.recipe,self.config))
        self.assertFalse(study.quality_method_match(self.new,self.old,self.recipe,self.config))
        altered=copy.deepcopy(self.config);altered['quality_method_equivalences'][0]['quality_only']=False
        self.assertFalse(study.quality_method_match(self.old,self.new,self.recipe,altered))

    def test_plan_validation_rejects_missing_or_modified_equivalence_evidence(self):
        config=copy.deepcopy(self.config)
        study.validate_quality_equivalences(config)
        unbound=copy.deepcopy(config);unbound['quality_method_equivalences'][0]['evidence_files']={str(ROOT/'diagnostics/powersgd-speed-20261118/distributed-hook-check.json'):file_hash(ROOT/'diagnostics/powersgd-speed-20261118/distributed-hook-check.json')}
        with self.assertRaisesRegex(ValueError,'adapter'):study.validate_quality_equivalences(unbound)
        config['quality_method_equivalences'][0]['evidence_files']={}
        with self.assertRaises(ValueError):study.validate_quality_equivalences(config)
        config=copy.deepcopy(self.config)
        key=next(iter(config['quality_method_equivalences'][0]['evidence_files']))
        config['quality_method_equivalences'][0]['evidence_files'][key]='wrong'
        with self.assertRaises(ValueError):study.validate_quality_equivalences(config)

    def test_frozen_study_detects_equivalence_evidence_change(self):
        import tempfile,shutil,uuid,sys
        from pathlib import Path
        from glval.common import write_json
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='quality-evidence-') as folder:
            folder=Path(folder);proof=folder/'proof.json';proof.write_text(__import__('json').dumps({'status':'approved','adapter_sha256':file_hash(ROOT/'methods/powersgd-r32-graph-v1/adapter.py')}))
            data=folder/'data.txt';data.write_text('fixture')
            entry={**self.entry,'evidence_files':{str(proof):file_hash(proof)}}
            recipe=read_json(ROOT/'recipes/llama130m-muon-full-offline-v5.json')
            recipe['required_paths']=[str(data)]
            config={'id':'test-quality-'+uuid.uuid4().hex[:10], 'search_seed':1243,'final_seeds':[1243,1244,1245],
              'execution':{'python':sys.executable},'quality_method_equivalences':[entry],
              'benchmarks':[{'id':'tiny','recipe':recipe,'methods':['powersgd-r32-graph-v1'],
                'learning_rates':[.005,.01,.02],'lr_argument':'lr','search_fraction':.3,'direction':'min','score_metrics':['final_eval_loss']}]}
            p=folder/'config.json';write_json(p,config);run=Path(study.make_study(p)['run'])
            try:
                self.assertTrue(study.verify_study(run))
                proof.write_text('{"status":"changed"}')
                with self.assertRaisesRegex(ValueError,'equivalence evidence changed'):study.verify_study(run)
            finally:shutil.rmtree(run)

    def test_actual_original_plan_reuses_only_quality_into_graph_plan(self):
        import tempfile,shutil,uuid,sys
        from pathlib import Path
        from glval.common import write_json
        from glval.plans import make_plan
        from glval.results import inspect_job
        tag='test-graph-cache-'+uuid.uuid4().hex[:8];created=[]
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix=tag+'-') as folder:
            folder=Path(folder);recipe=read_json(ROOT/'recipes/llama130m-muon-full-offline-v5.json')
            recipe['args'].update(num_training_steps=8,warmup_steps=2,save_every=16)
            recipe['completion']={'status':'completed','update_step':8,'completed_steps':8,'expected_steps':8}
            rp=folder/'recipe.json';write_json(rp,recipe)
            plans=[]
            try:
                for suffix,method in [('old','powersgd-paper-r32'),('new','powersgd-r32-graph-v1')]:
                    ep=folder/(suffix+'.json');write_json(ep,{'schema_version':1,'id':tag+'-'+suffix,
                        'recipe':str(rp),'methods':[method],'seeds':[1243],'execution':{'python':sys.executable}})
                    run=make_plan(ep);created.append(run);plans.append(read_json(run/'plan.json'))
                old,new=plans;old_job,new_job=old['jobs'][0],new['jobs'][0]
                output=created[0]/old_job['output'];output.mkdir(parents=True)
                write_json(output/'all_results.json',{**recipe['completion'],'final_eval_loss':3.1,'final_eval_ppl':22.2,'final_eval_tokens':100})
                metadata=read_json(created[0]/old_job['runtime']/'method.json')
                for rank in range(4):
                    write_json(output/f'runtime-rank-{rank}.json',{'method_id':old_job['method_id'],
                        'hook_registrations':1,'hook_calls':8,'last_bucket_calls':8,
                        'hook_source':'comm_hooks/powerSGD_hook.py','hook_sha256':old_job['runtime_files']['comm_hooks/powerSGD_hook.py'],
                        'parameters':{**metadata['parameters'],'start_compress_iter':1000},
                        'effective_state_configuration':{'matrix_approximation_rank':32,'use_error_feedback':'ef14'}})
                write_json(created[0]/'state.json',{'status':'completed','jobs':{old_job['id']:{'status':'completed','returncode':0,'elapsed_seconds':999}}})
                self.assertEqual(inspect_job(created[0],old_job,recipe)['status'],'verified')
                config={**self.config,'source_equivalences':[{'path':'candidate_adapter.py',
                    'old_sha256':old_job['runtime_files']['candidate_adapter.py'],'new_sha256':new_job['runtime_files']['candidate_adapter.py'],
                    'reason':'Reviewed original-kernel graph execution wrapper'}]}
                hit,rejected=study.find_reuse(new,new_job,[created[0]/'plan.json'],config)
                self.assertIsNotNone(hit,str(rejected));self.assertTrue(hit['quality_only_equivalence'])
                self.assertEqual(hit['source_method_id'],'powersgd-paper-r32')
                self.assertEqual(hit['target_method_id'],'powersgd-r32-graph-v1')
                self.assertEqual(hit['metrics']['final_eval_loss'],3.1)
                self.assertNotIn('elapsed_seconds',hit)
                config.pop('quality_method_equivalences')
                self.assertIsNone(study.find_reuse(new,new_job,[created[0]/'plan.json'],config)[0])
            finally:
                for run in created:shutil.rmtree(run)
