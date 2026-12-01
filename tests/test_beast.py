import numpy as np
import pytest
import torch

from beast.config import ROOT, load_config
from beast.data import ATTACK_TYPES, CITIES, simulate_users_4d
from beast.model import BEAST, beast_loss, info_nce_same_user
from beast.scoring import (GatingFusion, ScoreNormalizer, UserProfiles, gev_threshold, impossibility_score,
                           is_impossible_travel, mahalanobis)
from beast.train import ModalityScalers, batches


@pytest.fixture(scope="module")
def small():
    return simulate_users_4d(n_users=30, sessions_per_user=40, anomaly_rate=0.1, seed=7)


def test_simulator_shapes_and_labels(small):
    n = 30 * 40
    assert small.dev.shape == (n, 11) and small.geo.shape == (n, 10) and small.tmp.shape == (n, 5)
    assert small.net.shape == (n, 8) and small.hist.shape == (n, 8, 5) and small.act.shape == (n, 16)
    assert small.act.min() >= 0 and small.act.max() < 15
    assert small.label.sum() == 120
    types = small.meta.attack_type
    assert set(types[small.label == 1]) == set(ATTACK_TYPES)
    assert (types[small.label == 0] == "none").all()
    assert (small.meta.session[small.label == 1] > 0).all()  # anomalies always have a previous session
    assert set(small.meta.split) == {"train", "val", "test"}


def test_simulator_is_deterministic():
    a = simulate_users_4d(n_users=5, sessions_per_user=10, seed=3)
    b = simulate_users_4d(n_users=5, sessions_per_user=10, seed=3)
    assert np.array_equal(a.net, b.net) and np.array_equal(a.label, b.label)


def test_paper_config_matches_paper():
    cfg = load_config(ROOT / "configs" / "paper.yaml")
    assert cfg["data"]["n_users"] * cfg["data"]["sessions_per_user"] == 30_000
    assert cfg["data"]["n_users"] == 500 and cfg["data"]["anomaly_rate"] == 0.05
    assert len(ATTACK_TYPES) == 6 and len(CITIES) == 12


def test_network_only_attacks_deviate_in_network(small):
    t = small.meta.attack_type.to_numpy()
    req = small.net[:, 0]
    assert req[t == "none"].max() <= 10.0
    assert req[(t == "bot_attack") | (t == "credential_stuffing")].min() >= 20.0


def test_impossible_travel_delhi_to_tokyo():
    (dl, dn, _), (tl, tn, _) = CITIES["Delhi"], CITIES["Tokyo"]
    # ~5,850 km in 10 minutes -> ~35,000 km/h, far above 900 km/h
    assert is_impossible_travel(tl, tn, dl, dn, 10)[()]
    s = impossibility_score(np.array([tl]), np.array([tn]), np.array([dl]), np.array([dn]), np.array([10.0]), np.array([0]))
    assert s[0] == pytest.approx(0.6 * 2)  # speed term saturates at the clip value 2
    # same trip over 12 hours is feasible: speed ratio ~0.54
    s_ok = impossibility_score(np.array([tl]), np.array([tn]), np.array([dl]), np.array([dn]), np.array([720.0]), np.array([0]))
    assert not is_impossible_travel(tl, tn, dl, dn, 720)[()]
    assert 0.2 < s_ok[0] < 0.4
    # staying put with a new device only adds the device term
    s_dev = impossibility_score(np.array([dl]), np.array([dn]), np.array([dl]), np.array([dn]), np.array([30.0]), np.array([1]))
    assert s_dev[0] == pytest.approx(0.4)


def test_mahalanobis_toy():
    mu, cov = np.zeros(2), np.diag([4.0, 1.0])
    d = mahalanobis(np.array([[2.0, 0.0], [0.0, 2.0], [0.0, 0.0]]), mu, cov)
    assert d == pytest.approx([1.0, 4.0, 0.0], rel=1e-4)


def test_user_profiles_flag_off_profile_sessions():
    rng = np.random.default_rng(0)
    z = np.concatenate([rng.normal(0, 1, (50, 3)), rng.normal(10, 1, (50, 3))])
    users = np.array([0] * 50 + [1] * 50)
    prof = UserProfiles(shrinkage="none").fit(z, users)
    near, far = prof.score(np.array([[0, 0, 0], [0, 0, 0]]), np.array([0, 1]))
    assert near < 5 < far


def test_model_forward_and_loss(small):
    torch.manual_seed(0)
    model = BEAST(modal_dim=16, hidden_dim=32, latent_dim=8, lstm_hidden=8, action_emb=16)
    t = ModalityScalers().fit(small).tensors(small)
    b = next(batches(t, 32, False))
    out = model(b["dev"], b["geo"], b["tmp"], b["net"], b["hist"], b["act"])
    assert out["mu"].shape == (32, 8) and out["alpha"].shape == (32, 5)
    assert torch.allclose(out["alpha"].sum(1), torch.ones(32), atol=1e-5)
    assert out["net"].shape == (32, 8) and out["beh"].shape == (32, 16, 15)
    loss, parts = beast_loss(out, b, beta=0.5, lambda_con=0.1, tau=0.07)
    loss.backward()
    assert torch.isfinite(loss) and parts["rec"] > 0


def test_model_without_network_has_four_modalities(small):
    model = BEAST(modal_dim=16, hidden_dim=32, latent_dim=8, lstm_hidden=8, action_emb=16, use_network=False)
    t = ModalityScalers().fit(small).tensors(small)
    b = next(batches(t, 8, False))
    out = model(b["dev"], b["geo"], b["tmp"], b["net"], b["hist"], b["act"])
    assert out["alpha"].shape == (8, 4) and "net" not in out


def test_info_nce_prefers_same_user_alignment():
    users = torch.tensor([0, 0, 1, 1])
    aligned = torch.tensor([[1.0, 0], [1.0, 0], [0, 1.0], [0, 1.0]])
    mixed = torch.tensor([[1.0, 0], [0, 1.0], [1.0, 0], [0, 1.0]])
    assert info_nce_same_user(aligned, users) < info_nce_same_user(mixed, users)
    assert info_nce_same_user(aligned, torch.tensor([0, 1, 2, 3])) == 0


def test_gate_output_is_convex_combination():
    g = GatingFusion()
    s = torch.rand(10, 3)
    w = g.weights(s)
    assert torch.allclose(w.sum(1), torch.ones(10), atol=1e-6)
    comp = g(s)
    assert (comp >= s.min(1).values - 1e-6).all() and (comp <= s.max(1).values + 1e-6).all()


def test_normalizer_is_monotone_and_bounded():
    raw = np.array([[0.0], [1.0], [5.0], [1e6]])
    n = ScoreNormalizer().fit(np.array([[1.0], [2.0], [3.0]])).transform(raw)
    assert (np.diff(n[:, 0]) > 0).all() and n.max() < 1 and n.min() == 0


def test_gev_threshold_above_bulk():
    x = np.random.default_rng(0).exponential(0.05, 5000)
    tau = gev_threshold(x)
    assert tau > np.quantile(x, 0.99)
