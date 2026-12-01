"""Synthetic multi-modal session benchmark (paper Sec. V-A, ``simulate_users_4d``).

500 users x 60 sessions, 5% anomalies drawn uniformly from six attack types.
Each attack is placed in a specific modality on purpose; bot and credential
stuffing sessions deviate only in the network modality.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

# 12 home locations (lat, lon, region)
CITIES = {
    "Mumbai": (19.076, 72.877, "Asia"),
    "Delhi": (28.613, 77.209, "Asia"),
    "Tokyo": (35.689, 139.692, "Asia"),
    "Singapore": (1.352, 103.820, "Asia"),
    "London": (51.507, -0.127, "Europe"),
    "Paris": (48.856, 2.352, "Europe"),
    "Berlin": (52.520, 13.405, "Europe"),
    "New York": (40.712, -74.006, "NorthAmerica"),
    "Toronto": (43.653, -79.383, "NorthAmerica"),
    "Sao Paulo": (-23.550, -46.633, "SouthAmerica"),
    "Sydney": (-33.868, 151.209, "Oceania"),
    "Dubai": (25.204, 55.271, "MiddleEast"),
}
REGIONS = ["Asia", "Europe", "NorthAmerica", "SouthAmerica", "Oceania", "MiddleEast", "Other"]
DEVICES = ["chrome_win", "safari_mac", "firefox_linux", "android_app", "ios_app"]
RESOLUTIONS = ["1920x1080", "1366x768", "2560x1440", "390x844"]

ACTION_VOCAB = [
    "<pad>", "login", "browse_home", "search", "view_content", "play", "pause",
    "seek", "add_to_watchlist", "rate", "browse_category", "logout",
    "rapid_click", "scrape_pattern", "impossible_action",
]  # 15 action types, id 0 is padding
A = {a: i for i, a in enumerate(ACTION_VOCAB)}
ANOMALOUS_ACTIONS = ["rapid_click", "scrape_pattern", "impossible_action"]
TRANSITIONS = {
    "login": ["browse_home", "browse_category"],
    "browse_home": ["search", "view_content", "browse_category", "logout"],
    "browse_category": ["view_content", "search"],
    "search": ["view_content", "browse_category"],
    "view_content": ["play", "add_to_watchlist", "rate", "browse_home"],
    "play": ["pause", "seek", "rate", "browse_home"],
    "pause": ["play", "browse_home"],
    "seek": ["play"],
    "add_to_watchlist": ["browse_home", "view_content"],
    "rate": ["browse_home", "view_content", "logout"],
}

ATTACK_TYPES = [
    "impossible_travel", "new_device", "abnormal_time",
    "abnormal_session", "credential_stuffing", "bot_attack",
]

DIM_DEVICE, DIM_GEO, DIM_TEMPORAL, DIM_NETWORK = 11, 10, 5, 8
MAX_KM = 20015.0  # half the Earth's circumference


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (numpy-vectorised)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _h(s: str) -> float:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 16**8


def encode_device(device: str, resolution: str, fp_seed: str) -> np.ndarray:
    d = np.zeros(len(DEVICES)); d[DEVICES.index(device)] = 1
    r = np.zeros(len(RESOLUTIONS)); r[RESOLUTIONS.index(resolution)] = 1
    return np.concatenate([d, r, [_h("fonts" + fp_seed), _h("ua" + fp_seed)]])


def encode_geo(lat, lon, region, km_from_prev) -> np.ndarray:
    g = np.zeros(len(REGIONS)); g[REGIONS.index(region)] = 1
    return np.concatenate([g, [lat / 90.0, lon / 180.0, np.log1p(km_from_prev) / np.log1p(MAX_KM)]])


def encode_temporal(hour, dow, inter_min) -> np.ndarray:
    return np.array([
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
        np.log1p(min(inter_min, 10080)) / np.log1p(10080),
    ])


@dataclass
class Sessions:
    dev: np.ndarray      # (N, 11)
    geo: np.ndarray      # (N, 10)
    tmp: np.ndarray      # (N, 5)
    net: np.ndarray      # (N, 8)
    hist: np.ndarray     # (N, 8, 5) previous temporal vectors of the same user
    act: np.ndarray      # (N, 16) int64 action ids, 0 = pad
    label: np.ndarray    # (N,) 0 normal / 1 anomaly
    meta: pd.DataFrame   # user, attack_type, split, lat/lon, prev_lat/lon, delta_min, device

    def __len__(self) -> int:
        return len(self.label)

    def subset(self, mask: np.ndarray) -> "Sessions":
        return Sessions(self.dev[mask], self.geo[mask], self.tmp[mask], self.net[mask], self.hist[mask],
                        self.act[mask], self.label[mask], self.meta[mask].reset_index(drop=True))


def _actions(rng, anomalous: bool, length: int) -> list[int]:
    if anomalous:
        n = int(rng.integers(2, max(3, length // 2)))
        seq = ["login"] + [str(rng.choice(list(TRANSITIONS))) for _ in range(n - 1)]
        seq += [str(rng.choice(ANOMALOUS_ACTIONS)) for _ in range(length - n)]
    else:
        seq = ["login"]
        for _ in range(length - 2):
            seq.append(str(rng.choice(TRANSITIONS.get(seq[-1], ["browse_home"]))))
        seq.append("logout")
    ids = [A[a] for a in seq][:16]
    return ids + [0] * (16 - len(ids))


def _network(rng, prof: dict, attack: str) -> np.ndarray:
    """[req_rate/s, vpn, as_entropy, asn_match, subnet_match, log_bytes_per_req, failed_login_ratio, tls_fp_match]"""
    if attack in ("bot_attack", "credential_stuffing"):
        req = rng.uniform(20, 150)
        vpn = float(rng.random() < 0.71)
        ent = rng.uniform(0.7, 1.0)
        asn = float(rng.random() < 0.3)
        sub = float(rng.random() < 0.2)
        tls = float(rng.random() < 0.4)
        if attack == "bot_attack":
            byt = rng.normal(6.0, 0.5)
            fail = rng.beta(1, 30)
        else:
            byt = rng.normal(7.0, 0.4)
            fail = rng.beta(8, 2)
    else:
        req = float(np.clip(rng.lognormal(np.log(prof["req_base"]), 0.35), 0.1, 10.0))
        vpn = float(rng.random() < prof["vpn_p"])
        ent = float(np.clip(prof["ent_base"] + rng.normal(0, 0.05), 0, 1))
        asn = float(rng.random() < 0.95)
        sub = float(rng.random() < 0.9)
        byt = rng.normal(8.0, 0.3)
        fail = rng.beta(1, 30)
        tls = float(rng.random() < 0.97)
    return np.array([req, vpn, ent, asn, sub, byt, fail, tls])


def simulate_users_4d(n_users=500, sessions_per_user=60, anomaly_rate=0.05, seed=42,
                      history_len=8, action_len=16, train_frac=0.6, val_frac=0.15) -> Sessions:
    rng = np.random.default_rng(seed)
    n_total = n_users * sessions_per_user
    n_anom = int(round(n_total * anomaly_rate))

    # Pick anomalous slots (never a user's first session, so a previous session exists)
    # and assign attack types as evenly as possible.
    slots = np.array([(u, s) for u in range(n_users) for s in range(1, sessions_per_user)])
    chosen = slots[rng.choice(len(slots), size=n_anom, replace=False)]
    types = np.array([ATTACK_TYPES[i % len(ATTACK_TYPES)] for i in range(n_anom)])
    rng.shuffle(types)
    attack_of = {(int(u), int(s)): t for (u, s), t in zip(chosen, types)}

    city_names = list(CITIES)
    rows, dev, geo, tmp, net, hist, act = [], [], [], [], [], [], []
    t0 = pd.Timestamp("2026-01-01")

    for u in range(n_users):
        uid = f"user_{u:04d}"
        home = str(rng.choice(city_names))
        hlat, hlon, region = CITIES[home]
        hlat += rng.normal(0, 0.5); hlon += rng.normal(0, 0.5)
        known = [str(d) for d in rng.choice(DEVICES, size=2, replace=False, p=[.35, .25, .15, .15, .10])]
        res = {d: str(rng.choice(RESOLUTIONS)) for d in DEVICES}
        lo, hi = int(rng.integers(7, 11)), int(rng.integers(19, 24))
        prof = dict(req_base=rng.uniform(1, 6), vpn_p=rng.uniform(0.02, 0.08), ent_base=rng.uniform(0.1, 0.4))
        freq = rng.uniform(3, 14)  # logins per week

        last_t, last_lat, last_lon = t0, hlat, hlon
        user_tmp: list[np.ndarray] = []
        for s in range(sessions_per_user):
            attack = attack_of.get((u, s), "none")
            gap_h = float(rng.exponential(168 / freq)) + 0.5
            st = last_t + pd.Timedelta(hours=gap_h)
            hour = int(rng.integers(lo, hi))
            device = known[0] if rng.random() < 0.85 else known[1]
            fp_seed = f"{uid}-{device}"
            lat, lon, reg = hlat + rng.normal(0, 0.2), hlon + rng.normal(0, 0.2), region

            if attack == "impossible_travel":
                far = str(rng.choice([c for c in city_names if haversine(CITIES[c][0], CITIES[c][1], hlat, hlon) > 3000]))
                lat, lon, reg = CITIES[far][0] + rng.normal(0, 0.3), CITIES[far][1] + rng.normal(0, 0.3), CITIES[far][2]
                st = last_t + pd.Timedelta(minutes=float(rng.uniform(10, 59)))
                hour = st.hour
            elif attack == "new_device":
                device = str(rng.choice([d for d in DEVICES if d not in known]))
                fp_seed = f"{uid}-{device}-new-{rng.integers(1_000_000)}"
            elif attack == "abnormal_time":
                hour = int(rng.integers(0, 5))
            st = st.normalize() + pd.Timedelta(hours=hour, minutes=st.minute) if attack != "impossible_travel" else st
            if st <= last_t:
                st = last_t + pd.Timedelta(minutes=float(rng.uniform(10, 59)))
            delta_min = (st - last_t).total_seconds() / 60.0
            km = float(haversine(lat, lon, last_lat, last_lon))

            t_vec = encode_temporal(st.hour, st.day_of_week, delta_min)
            h = np.zeros((history_len, DIM_TEMPORAL))
            prev = user_tmp[-history_len:]
            if prev:
                h[-len(prev):] = np.stack(prev)

            dev.append(encode_device(device, res[device], fp_seed))
            geo.append(encode_geo(lat, lon, reg, km))
            tmp.append(t_vec)
            net.append(_network(rng, prof, attack))
            hist.append(h)
            act.append(_actions(rng, attack == "abnormal_session", int(rng.integers(6, action_len + 1))))
            rows.append(dict(user=u, session=s, timestamp=st, attack_type=attack, label=int(attack != "none"),
                             lat=lat, lon=lon, prev_lat=last_lat, prev_lon=last_lon, delta_min=delta_min,
                             device=device, known_devices="|".join(known)))
            user_tmp.append(t_vec)
            last_t, last_lat, last_lon = st, lat, lon

    meta = pd.DataFrame(rows)
    n_tr = int(round(sessions_per_user * train_frac))
    n_va = int(round(sessions_per_user * val_frac))
    meta["split"] = np.where(meta.session < n_tr, "train", np.where(meta.session < n_tr + n_va, "val", "test"))
    return Sessions(
        dev=np.asarray(dev, np.float32), geo=np.asarray(geo, np.float32), tmp=np.asarray(tmp, np.float32),
        net=np.asarray(net, np.float32), hist=np.asarray(hist, np.float32), act=np.asarray(act, np.int64),
        label=meta.label.to_numpy(np.int64), meta=meta,
    )


def simulate_from_config(cfg: dict, seed: int) -> Sessions:
    d, sp = cfg["data"], cfg["split"]
    return simulate_users_4d(d["n_users"], d["sessions_per_user"], d["anomaly_rate"], seed,
                             d["history_len"], d["action_len"], sp["train_frac"], sp["val_frac"])
