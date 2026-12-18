"""CPU regression checks for full retraining in the v1.1 end-to-end path."""
import unittest

import numpy as np
import torch

from gam2 import DGMoEBNN, GASA


class TestRetraining(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = DGMoEBNN(1, 2, hidden_size=20, use_conv=False,
                              base_layers=2, expert_layers=1, hf_layers=0,
                              activation='tanh', routing_init=-1.5)

    def test_fresh_parameters_and_architecture(self):
        old = self.model
        with torch.no_grad():
            for param in old.parameters():
                param.zero_()
        new = old.rebuild_same()
        self.assertEqual(new.architecture_summary(), old.architecture_summary())
        self.assertEqual(str(new), str(old))
        self.assertTrue(any(torch.count_nonzero(p) for p in new.parameters()))
        self.assertTrue(all(p.data_ptr() != q.data_ptr()
                            for p, q in zip(old.parameters(), new.parameters())))
        self.assertTrue(torch.allclose(new.routing_gates.weight,
                                       torch.full_like(new.routing_gates.weight, -1.5)))

    def test_acquisition_and_full_retraining(self):
        self.run_cycle(False)

    def test_variance_filter_and_retraining(self):
        self.run_cycle(True)

    def run_cycle(self, variance_filter):
        fns = [lambda x: x ** 2, lambda x: x ** 3, lambda x: x ** 2 + x]
        x = torch.linspace(0., 1., 10).reshape(-1, 1)
        datasets = [(x, fn(x)) for fn in fns]
        params = dict(e2e_epochs=2, e2e_hf_weight=5.)
        loop = GASA(self.model, 1, np.array([[0., 1.]]), [1., 2., 10.],
                    fns, hf_test_X=x.numpy(), hf_test_y=fns[2](x.numpy()),
                    n_candidates=50, max_iterations=1, verbose=False,
                    variance_filter=variance_filter,
                    initial_train_kwargs=params,
                    retrain_train_kwargs=params)
        if variance_filter:
            select = loop.sample_selector.select_samples
            capture = {}

            def checked_select(model, k, device):
                self.assertEqual(k, 10)
                points = select(model, k, device)
                with torch.no_grad():
                    v = model(torch.as_tensor(points, dtype=torch.float32))[1]
                capture["expected"] = points[v[:, 0].numpy() >= 0.9 * v.max().item()]
                return points

            loop.sample_selector.select_samples = checked_select
        history = loop.run(datasets, torch.device('cpu'))
        if variance_filter:
            added = torch.cat([d[0][10:] for d in datasets]).flatten().numpy()
            np.testing.assert_allclose(np.sort(added),
                                       np.sort(capture["expected"].ravel()), atol=1e-6)
            self.assertEqual(len(added), history["batch_sizes"][0])
        self.assertIsNot(loop.model, self.model)
        self.assertEqual(len(history['n_samples']), 1)
        self.assertGreater(sum(history['n_samples'][0]), 30)
        self.assertEqual(len(history['rmse']), 2)
        self.assertTrue(np.isfinite(history['rmse']).all())


if __name__ == '__main__':
    unittest.main()
