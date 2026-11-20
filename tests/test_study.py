"""CPU tests for selection, reuse identity and honest aggregation."""
import unittest
from glval import study


class StudyTests(unittest.TestCase):
    def test_selection_requires_complete_finite_grid_and_breaks_ties_by_lower_lr(self):
        with self.assertRaises(ValueError):
            study.select_lr({0.01: 0.8}, [0.01, 0.02], 'max')
        self.assertEqual(study.select_lr({0.01: 0.8, 0.02: 0.8}, [0.01, 0.02], 'max'), 0.01)
        self.assertEqual(study.select_lr({0.01: 3., 0.02: 2.}, [0.01, 0.02], 'min'), 0.02)
        with self.assertRaises(ValueError):
            study.select_lr({0.01: float('nan')}, [0.01], 'min')

    def test_boundary_extension_is_one_factor_two_step(self):
        self.assertEqual(study.boundary_extension([.01, .02, .04], .01), .005)
        self.assertEqual(study.boundary_extension([.01, .02, .04], .04), .08)
        self.assertIsNone(study.boundary_extension([.01, .02, .04], .02))

    def test_protocol_never_matches_full_to_prefix_or_changes_optimizer_split(self):
        recipe={'workload':'llama','args':{'lr':.01,'optimizer':'muon'},'world_size':4,
                'compression_start_step':1000,'evaluation_split':'validation'}
        full=study.recipe_identity(recipe)
        self.assertNotEqual(full,study.recipe_identity({**recipe,'search_budget':{'fraction':.3}}))
        self.assertNotEqual(full,study.recipe_identity({**recipe,'args':{'lr':.01,'optimizer':'adamw'}}))
        self.assertNotEqual(full,study.recipe_identity({**recipe,'validation_split':{'fraction':.1,'seed':7}}))
        self.assertEqual(full,study.recipe_identity({**recipe,'id':'different','notes':'metadata','tracking':{'mode':'offline'}}))

    def test_stats_use_sample_sd_and_expose_tuning_seed(self):
        result=study.aggregate_seeds({1243: .8,1244:.9,1245:1.0},1243)
        self.assertAlmostEqual(result['mean'],.9)
        self.assertAlmostEqual(result['sample_std'],.1)
        self.assertEqual(result['search_seed'],1243)
        self.assertEqual(result['independent_confirmation'],False)

    def test_dual_metric_selection_uses_unrounded_values(self):
        self.assertAlmostEqual(study.metric_score({'a':.8,'b':.9},['a','b']),.85)
        with self.assertRaises(ValueError):study.metric_score({'a':.8},['a','b'])

    def test_execution_flag_is_checked_before_any_paths_or_gpu_access(self):
        with self.assertRaisesRegex(ValueError,'execute'):
            study.run_study('/missing','4,5,6,7',False)

    def test_runtime_identity_keeps_algorithm_but_ignores_metadata(self):
        old={'comm_hooks/h.py':'a','c4/run_llama_pretraining.py':'d','glval/bridge.py':'b',
             'recipe.json':'r','method.json':'m','mnli_evaluation_bridge.json':'x'}
        self.assertEqual(study.source_identity({'runtime_files':old}),
                         {'comm_hooks/h.py':'a','c4/run_llama_pretraining.py':'d','glval/bridge.py':'b'})
        self.assertFalse(study.compatible_sources({'driver.py':'old'},{'driver.py':'new'},[]))
        self.assertTrue(study.compatible_sources({'driver.py':'old'},{'driver.py':'new'},
            [{'path':'driver.py','old_sha256':'old','new_sha256':'new','reason':'Reviewed evaluation-only metadata'}]))

    def test_holdout_recipe_recalculates_steps_and_cannot_reuse_test(self):
        base={'schema_version':1,'id':'tiny-cifar','workload':'resnet','world_size':4,
              'compression_start_step':500,'evaluation_split':'test',
              'required_paths':['/some/cifar'], 'args':{'epochs':40,'batch-size':32,'lr':.005},
              'completion':{'status':'completed','epoch':40,'update_step':15640,'test_samples':10000},
              'metrics':['final_test_accuracy','final_test_loss']}
        b={'id':'cifar10','recipe':base,'lr_argument':'lr',
           'validation_split':{'fraction':.1,'seed':20261120}}
        search=study.trial_recipe(b,.005,'search')
        final=study.trial_recipe(b,.005,'final')
        self.assertEqual(search['completion']['update_step'],14080)
        self.assertEqual(search['completion']['validation_samples'],5000)
        self.assertEqual(final['completion']['update_step'],15640)
        self.assertNotEqual(study.recipe_identity(search),study.recipe_identity(final))

    def test_changed_execution_bridge_requires_explicit_source_review(self):
        old=study.source_identity({'runtime_files':{'driver.py':'same','glval/bridge.py':'old'}})
        new=study.source_identity({'runtime_files':{'driver.py':'same','glval/bridge.py':'new'}})
        self.assertFalse(study.compatible_sources(old,new,[]))

    def test_added_runtime_helper_requires_review_of_that_addition(self):
        self.assertFalse(study.compatible_sources({'driver.py':'same'},
            {'driver.py':'same','glval/budgets.py':'new'},[]))
        self.assertTrue(study.compatible_sources({'driver.py':'same'},
            {'driver.py':'same','glval/budgets.py':'new'},
            [{'path':'glval/budgets.py','old_sha256':None,'new_sha256':'new','reason':'Reviewed new runtime helper; full recipe no-op'}]))

    def test_structured_nonfinite_metrics_are_divergence_without_log_markers(self):
        import json,tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'output';p.mkdir()
            (p/'all_results.json').write_text(json.dumps({'final_eval_loss':float('nan')}))
            self.assertTrue(study._numerical_failure(Path(folder),{'output':'output'},['final_eval_loss']))
            (p/'all_results.json').write_text(json.dumps({'other':1}))
            self.assertFalse(study._numerical_failure(Path(folder),{'output':'output'},['final_eval_loss']))
