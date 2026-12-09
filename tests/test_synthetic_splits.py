import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
from PIL import Image
import torch
import yaml

from datasets.build_dataset import build_deblur_records
from datasets.classifier_dataset import build_records
from scripts.generate_synthetic import generate
from utils.utils_io import sha256
from utils.utils_config import read_deblur_config


class SyntheticSplitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        assignments = self.root / 'assignments.csv'
        rows = []
        for split in ('train', 'val'):
            for cluster in range(5):
                image_id = f'{split}_{cluster}'
                path = self.root / f'{image_id}.png'
                Image.fromarray(np.full((16, 16, 3), 20 + len(rows), dtype=np.uint8)).save(path)
                rows.append(dict(image_id=image_id, hq_path=str(path), lq_path=str(path),
                                 cluster_id=cluster, split=split))
        with assignments.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        kernels = self.root / 'kernels.npy'
        np.save(kernels, np.ones((5, 3, 3), dtype=np.float32) / 9)
        (self.root / 'scores.json').write_text(json.dumps({
            'settings': {'size': 3}, 'image_ids': [r['image_id'] for r in rows],
            'labels': [r['cluster_id'] for r in rows],
            'train_indices': list(range(5)), 'val_indices': list(range(5, 10)),
        }))
        self.train_dir = self.root / 'train_synthetic'
        self.val_dir = self.root / 'val_synthetic'
        self.config = {
            'dataset': {'assignments': str(assignments), 'synthetic_dir': str(self.train_dir),
                        'sources': ['original', 'synthetic']},
            'synthetic': {'kernels': str(kernels), 'seed': 42,
                          'sigma_min': 0.01, 'sigma_max': 0.04},
            'kernel': {'path': str(kernels)},
        }

    def generate(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return generate(self.config, **kwargs)

    def assert_training_rejects(self, folder):
        config = copy.deepcopy(self.config)
        config['dataset']['synthetic_dir'] = str(folder)
        with self.assertRaises(ValueError):
            build_records(config, 'original_plus_synthetic')
        with self.assertRaises(ValueError):
            build_deblur_records(config)

    def test_separate_generation_does_not_change_training(self):
        train_manifest = self.generate()
        before = build_deblur_records(self.config)
        train_hash = sha256(self.train_dir / 'manifest.json')
        val_manifest = self.generate(split='val', output_dir=self.val_dir)
        self.assertEqual(len(train_manifest['images']), 20)
        self.assertEqual(len(val_manifest['images']), 20)
        self.assertEqual(val_manifest['total_train_count'], 0)
        self.assertEqual(val_manifest['total_val_count'], 25)
        self.assertTrue(all(r['split'] == 'val' for r in val_manifest['images']))
        self.assertTrue(all(r['image_id'].startswith('val_') for r in val_manifest['images']))
        self.assertEqual(before, build_deblur_records(self.config))
        self.assertEqual(train_hash, sha256(self.train_dir / 'manifest.json'))
        self.assertEqual(val_manifest, self.generate(split='val', output_dir=self.val_dir))
        self.assert_training_rejects(self.val_dir)

    def test_legacy_train_manifest_stays_unchanged_and_usable(self):
        manifest = self.generate()
        del manifest['settings']['source_split']
        path = self.train_dir / 'manifest.json'
        path.write_text(json.dumps(manifest))
        before = sha256(path)
        self.assertEqual(manifest, self.generate())
        self.assertEqual(before, sha256(path))
        train, val, _ = build_deblur_records(self.config)
        self.assertEqual((len(train), len(val)), (25, 5))

    def test_val_cannot_use_default_training_output(self):
        for output in (None, self.train_dir):
            with self.assertRaises(ValueError):
                self.generate(split='val', output_dir=output)
        self.assertFalse(self.train_dir.exists())

    def test_relabeling_val_manifest_cannot_bypass_image_id_check(self):
        manifest = self.generate(split='val', output_dir=self.val_dir)
        manifest['settings']['source_split'] = 'train'
        for row in manifest['images']:
            row['split'] = 'train'
        (self.val_dir / 'manifest.json').write_text(json.dumps(manifest))
        self.assert_training_rejects(self.val_dir)

    def test_val_record_in_train_manifest_is_rejected(self):
        manifest = self.generate()
        manifest['images'][0]['split'] = 'val'
        (self.train_dir / 'manifest.json').write_text(json.dumps(manifest))
        self.assert_training_rejects(self.train_dir)
        with self.assertRaises(ValueError):
            self.generate()

    def test_val_output_cannot_be_reused_for_train_generation(self):
        self.generate(split='val', output_dir=self.val_dir)
        before = sha256(self.val_dir / 'manifest.json')
        with self.assertRaises(ValueError):
            self.generate(output_dir=self.val_dir)
        self.assertEqual(before, sha256(self.val_dir / 'manifest.json'))

    def test_div2k_validation_generation_is_rejected(self):
        self.config['synthetic']['source'] = 'div2k_train'
        with self.assertRaisesRegex(ValueError, 'DIV2K'):
            self.generate(split='val', output_dir=self.val_dir)

    def final_config(self):
        config = copy.deepcopy(self.config)
        config['training'] = {'mode': 'final'}
        config['dataset']['validation_synthetic_dir'] = str(self.val_dir)
        return config

    def test_final_includes_both_original_and_synthetic_splits(self):
        self.generate()
        self.generate(split='val', output_dir=self.val_dir)
        config = self.final_config()
        train, val, provenance = build_deblur_records(config)
        self.assertEqual((len(train), len(val)), (50, 0))
        self.assertEqual(sum(r['split'] == 'val' for r in train), 25)
        self.assertEqual(len({(r['image_id'], r['cluster_id']) for r in train}), 50)
        self.assertIn('validation_synthetic_manifest_sha256', provenance)
        # Removing the explicit final mode must never import held-out samples.
        del config['training']['mode']
        with self.assertRaisesRegex(ValueError, 'only allowed for final'):
            build_deblur_records(config)

    def test_final_original_uses_all_images_without_synthetic(self):
        config = copy.deepcopy(self.config)
        config['dataset']['sources'] = ['original']
        config['training'] = {'mode': 'final'}
        train, val, _ = build_deblur_records(config)
        self.assertEqual((len(train), len(val)), (10, 0))
        self.assertEqual(len({r['image_id'] for r in train}), 10)

    def test_final_requires_complete_matching_val_pool(self):
        self.generate()
        config = self.final_config()
        with self.assertRaises(FileNotFoundError):
            build_deblur_records(config)
        manifest = self.generate(split='val', output_dir=self.val_dir)
        path = self.val_dir / 'manifest.json'
        incomplete = copy.deepcopy(manifest)
        incomplete['images'].pop()
        path.write_text(json.dumps(incomplete))
        with self.assertRaisesRegex(ValueError, 'exactly four'):
            build_deblur_records(config)
        manifest['settings']['seed'] += 1
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'settings differ'):
            build_deblur_records(config)

    def test_all_final_yaml_configs_are_valid_and_separate(self):
        configs = list(Path('config/deblur/final').glob('*.yaml'))
        self.assertEqual(len(configs), 8)
        for path in configs:
            with self.subTest(config=path.name):
                config = read_deblur_config(path)
                self.assertEqual(config['training']['mode'], 'final')
                self.assertNotIn('validate_every', config['training'])
                base = read_deblur_config(path.parent.parent / path.name)
                self.assertNotEqual(config['experiment']['output_dir'], base['experiment']['output_dir'])
                self.assertEqual(config['model'], base['model'])
                self.assertEqual(config['dataset']['sources'], base['dataset']['sources'])

    def smoke_config(self, conditioned=False):
        config = self.final_config()
        config['experiment'] = {'output_dir': str(self.root / 'run')}
        config['dataset']['crop_size'] = 16
        config['runtime'] = {'device': 'cpu', 'num_threads': 1, 'num_workers': 0, 'seed': 42, 'amp': False}
        config['model'] = {'name': 'kamir' if conditioned else 'nafnet', 'initialization': 'scratch',
                           'args': {'width': 2, 'encoder_blocks': [1, 1, 1, 1], 'middle_blocks': 1,
                                    'decoder_blocks': [1, 1, 1, 1], 'kernel_size': 3,
                                    'embedding_dim': 2, 'train_size': 16}}
        config['training'] = {'mode': 'final', 'iterations': 3, 'batch_size': 2,
                              'save_every': 2, 'log_every': 2, 'milestones': [],
                              'optimizer': 'adamw', 'scheduler': 'constant', 'lr': 0.0001,
                              'betas': [0.9, 0.999], 'weight_decay': 0.0001, 'grad_clip': 1.0}
        return config

    def run_trainer(self, config, resume=None):
        import train_deblur
        path = self.root / 'smoke.yaml'
        path.write_text(yaml.safe_dump(config))
        argv = ['train_deblur.py', '--config', str(path), '--no-tensorboard']
        if resume:
            argv += ['--resume', str(resume)]
        classifier = Mock(side_effect=AssertionError('Final must not run classifier inference'))
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            stack.enter_context(patch('sys.argv', argv))
            stack.enter_context(patch.object(train_deblur, 'ValidationGrids', side_effect=AssertionError('No validation grids')))
            stack.enter_context(patch.object(train_deblur, 'metrics_from_images', side_effect=AssertionError('No validation scoring')))
            stack.enter_context(patch.object(train_deblur, 'load_deblur_classifier', return_value=(classifier, {'fixture': True})))
            train_deblur.main()
        classifier.assert_not_called()

    def test_final_stops_exactly_without_validation_and_can_resume(self):
        import train_deblur
        self.generate()
        self.generate(split='val', output_dir=self.val_dir)
        config = self.smoke_config(conditioned=True)
        self.run_trainer(config)
        output = Path(config['experiment']['output_dir'])
        completed = torch.load(output / 'final.pt', weights_only=True)
        self.assertEqual(completed['update'], 3)  # Not a save interval/milestone.
        self.assertIsNone(completed['best'])
        self.assertEqual(completed['val_records'], [])
        self.assertEqual(completed['history']['validation'], [])
        self.assertFalse((output / 'best.pt').exists())
        self.assertFalse((output / 'validation').exists())
        self.assertEqual(len(completed['train_records']), 50)
        self.assertEqual(torch.load(output / 'last.pt', weights_only=True)['update'], 3)
        # Resume from an actual interrupted run with the same fixed budget.
        config['experiment']['output_dir'] = str(self.root / 'resumed')
        save = train_deblur.save_checkpoint
        def stop_after_checkpoint(path, value):
            save(path, value)
            if Path(path).name == 'last.pt' and value['update'] == 2:
                raise InterruptedError('test interruption')
        with patch.object(train_deblur, 'save_checkpoint', side_effect=stop_after_checkpoint):
            with self.assertRaises(InterruptedError):
                self.run_trainer(config)
        resumed_dir = Path(config['experiment']['output_dir'])
        self.run_trainer(config, resume=resumed_dir / 'last.pt')
        resumed = torch.load(resumed_dir / 'final.pt', weights_only=True)
        self.assertEqual(resumed['update'], 3)
        self.assertEqual(resumed['history'], completed['history'])
        for key, tensor in completed['model'].items():
            self.assertTrue(torch.equal(tensor, resumed['model'][key]), key)

    def test_final_config_rejects_validation_and_split_rejects_val_pool(self):
        config = self.smoke_config()
        path = self.root / 'invalid.yaml'
        config['training']['validate_every'] = 1
        path.write_text(yaml.safe_dump(config))
        with self.assertRaisesRegex(ValueError, 'does not run validation'):
            read_deblur_config(path)
        config['training']['mode'] = 'split'
        path.write_text(yaml.safe_dump(config))
        with self.assertRaisesRegex(ValueError, 'requires final'):
            read_deblur_config(path)


if __name__ == '__main__':
    unittest.main()
