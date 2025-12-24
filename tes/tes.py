import pandas as pd
import numpy as np

# =========================================================
# 1) DISKRETISASI DATA BMKG -> bmkg_model.csv (siap Rough Set)
#    Input CSV wajib punya kolom:
#    TANGGAL,TAVG,RH_AVG,RR,FF_AVG
# =========================================================

MISSING_SENTINELS = {8888, 9999, 9998, 7777, -9999}

def to_numeric_clean(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    s = s.mask(s.isin(MISSING_SENTINELS), np.nan)
    return s

def cat_rh(rh):
    if pd.isna(rh): return np.nan
    if rh < 60: return "rendah"
    if rh <= 80: return "sedang"
    return "tinggi"

def cat_ff(ff_ms):
    # Asumsi m/s
    if pd.isna(ff_ms): return np.nan
    if ff_ms < 3.4: return "rendah"
    if ff_ms <= 7.9: return "sedang"
    return "tinggi"

def cat_rr(rr_mm, threshold=1.0):
    if pd.isna(rr_mm): return np.nan
    return "iya" if rr_mm >= threshold else "tidak"

def discretize_bmkg(input_csv="data.csv", out_model_csv="bmkg_model.csv", rr_threshold=1.0, drop_na=True):
    df = pd.read_csv(input_csv)

    required = ["TANGGAL", "TAVG", "RH_AVG", "RR", "FF_AVG"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}\nKolom yang ada: {list(df.columns)}")

    # Clean numerik
    df["TAVG"]   = to_numeric_clean(df["TAVG"])
    df["RH_AVG"] = to_numeric_clean(df["RH_AVG"])
    df["RR"]     = to_numeric_clean(df["RR"])
    df["FF_AVG"] = to_numeric_clean(df["FF_AVG"])

    # TAVG pakai tercile (P33, P66)
    t = df["TAVG"].dropna()
    if t.nunique() >= 3:
        p33, p66 = t.quantile([0.33, 0.66]).values
    else:
        p33 = p66 = t.median()

    def cat_tavg(x):
        if pd.isna(x): return np.nan
        if x <= p33: return "rendah"
        if x <= p66: return "sedang"
        return "tinggi"

    # Diskretisasi
    df["TAVG"]   = df["TAVG"].apply(cat_tavg)
    df["RH_AVG"] = df["RH_AVG"].apply(cat_rh)
    df["FF_AVG"] = df["FF_AVG"].apply(cat_ff)
    df["RR"]     = df["RR"].apply(lambda x: cat_rr(x, rr_threshold))

    if drop_na:
        df = df.dropna(subset=["TAVG", "RH_AVG", "FF_AVG", "RR"]).copy()

    # Buang TANGGAL agar tidak merusak rough set (ID akan dibuat oleh kelas dosen)
    df = df.drop(columns=["TANGGAL"])

    # Urutan kolom: kondisi dulu, keputusan (RR) terakhir
    df = df[["TAVG", "RH_AVG", "FF_AVG", "RR"]]

    df.to_csv(out_model_csv, index=False)

    print("=== DISKRETISASI SELESAI ===")
    print(f"Saved: {out_model_csv}")
    print(f"TAVG batas tercile: P33={p33:.3f}, P66={p66:.3f}")
    print("Distribusi keputusan RR:")
    print(df["RR"].value_counts(dropna=False))
    return out_model_csv


# =========================================================
# 2) KODE ROUGH SET DOSEN (DIPAKAI LANGSUNG)
# =========================================================

class RoughSet:
    def __init__(self, filename, decision):
        self.df = pd.read_csv(filename)  # membaca data dari file csv
        self.df['index'] = ["x"+str(i+1) for i in range(len(self.df))]  # menambahkan kolom
        self.df = self.df.set_index('index')  # mengkonfigurasi index
        self.columns = list(self.df.columns)  # mengambil nama kolom (atribut)
        self.decision = decision
        self.attrs = self.columns.copy()  # salin atribut
        del self.attrs[self.columns.index(decision)]  # hapus decision, sehingga hanya atribut kondisi saja

    def get_group_decision(self):
        group_decision = dict()
        for index, row in self.df.iterrows():
            if row[self.decision] not in group_decision:
                group_decision[row[self.decision]] = set()
            group_decision[row[self.decision]].add(index)
        return group_decision

    def get_group_attributes(self, attributes):
        group_attribute = list()
        for index1, row1 in self.df.iterrows():
            group = set()
            group.add(index1)
            for index2, row2 in self.df.iterrows():
                equal_attributes = 0
                for attr in attributes:
                    if row1[attr] == row2[attr]:
                        equal_attributes += 1
                if equal_attributes == len(attributes):
                    group.add(index2)
            if group not in group_attribute:
                group_attribute.append(group)
        return group_attribute

    def get_approximation(self, attributes):
        lower = dict()
        upper = dict()
        group_decision = self.get_group_decision()
        group_attribute = self.get_group_attributes(attributes)
        for label, group_label in group_decision.items():
            lower[label] = set()
            upper[label] = set()
            for group_attr in group_attribute:
                # Lower
                if group_attr.issubset(group_label):
                    lower[label] = lower[label].union(group_attr)

                # Upper
                intersec = group_attr.intersection(group_label)
                if len(intersec) > 0:
                    upper[label] = upper[label].union(group_attr)
        return lower, upper

    def get_consistency(self, attributes):
        total_lower = 0
        lower, _ = self.get_approximation(attributes)
        for _, index in lower.items():
            total_lower += len(index)
        consistency = total_lower / len(self.df)
        return consistency

    def get_sig(self, attr, attributes):
        k1 = self.get_consistency(attributes)
        attribute_minus_attr = attributes.copy()
        del attribute_minus_attr[attributes.index(attr)]
        k2 = self.get_consistency(attribute_minus_attr)
        return (k1 - k2) / k1 if k1 != 0 else 0.0


class VariablePrecisionRoughSet(RoughSet):
    def __init__(self, filename, decision, beta):
        super().__init__(filename, decision)
        self.beta = beta

    def get_approximation(self, attributes):
        alfa = 1 - self.beta
        lower = dict()
        upper = dict()
        group_decision = self.get_group_decision()
        group_attribute = self.get_group_attributes(attributes)
        for label, group_label in group_decision.items():
            lower[label] = set()
            upper[label] = set()
            for group_attr in group_attribute:
                inclusion_degree = len(group_attr.intersection(group_label)) / len(group_attr)
                if inclusion_degree >= self.beta:
                    lower[label] = lower[label].union(group_attr)
                if inclusion_degree > alfa:
                    upper[label] = upper[label].union(group_attr)
        return lower, upper


# =========================================================
# 3) RUN SEMUA: DISKRETISASI -> ROUGH SET -> SIG + KONSISTENSI
# =========================================================

if __name__ == "__main__":
    # UBAH jika nama file input kamu berbeda
    INPUT_BMKG = "data.csv"

    # (A) Buat dataset siap rough set
    model_csv = discretize_bmkg(
        input_csv=INPUT_BMKG,
        out_model_csv="bmkg_model.csv",
        rr_threshold=1.0,   # hujan=iya jika RR >= 1.0 mm/hari
        drop_na=True
    )

    # (B) Jalankan Rough Set & VPRS
    model1 = RoughSet(model_csv, "RR")
    model2 = VariablePrecisionRoughSet(model_csv, "RR", 0.6)

    konsistensi1 = model1.get_consistency(model1.attrs)
    konsistensi2 = model2.get_consistency(model2.attrs)

    print("\n=== HASIL KONSISTENSI ===")
    print(f"Konsistensi Rough Set: {konsistensi1}")
    print(f"Konsistensi VPRS (beta=0.6): {konsistensi2}")

    print("\n=== SIGNIFICANCE (Rough Set) ===")
    for a in model1.attrs:
        print(f"Sig {a}: {model1.get_sig(a, model1.attrs)}")

    print("\n=== SIGNIFICANCE (VPRS) ===")
    for a in model2.attrs:
        print(f"Sig {a}: {model2.get_sig(a, model2.attrs)}")

    # Ranking atribut (opsional)
    ranked = sorted(model1.attrs, key=lambda a: model1.get_sig(a, model1.attrs), reverse=True)
    print("\nRanking atribut (Rough Set) dari paling penting:", ranked)

# ============================================================
# TAMBAHAN: TABEL LOWER/UPPER APPROX + DECISION RULES (IF–THEN)
# Cocok untuk output dari model1 = RoughSet(...) dan model2 = VariablePrecisionRoughSet(...)
# ============================================================

from collections import defaultdict
import pandas as pd

def _format_set(s):
    # biar enak dibaca: x1,x2,x3...
    return "{" + ", ".join(sorted(s, key=lambda x: int(x[1:]))) + "}"

def make_approx_table(model, attributes, title="Rough Set"):
    """
    Buat tabel Lower, Upper, Boundary per label keputusan.
    """
    lower, upper = model.get_approximation(attributes)

    rows = []
    for label in sorted(lower.keys(), key=str):
        L = lower[label]
        U = upper[label]
        boundary = U - L
        rows.append({
            "label_decision": label,
            "lower_count": len(L),
            "upper_count": len(U),
            "boundary_count": len(boundary),
            "lower_set": _format_set(L),
            "upper_set": _format_set(U),
            "boundary_set": _format_set(boundary),
        })

    df_table = pd.DataFrame(rows)
    print(f"\n=== TABEL APPROXIMATION ({title}) ===")
    print(df_table[["label_decision","lower_count","upper_count","boundary_count"]].to_string(index=False))
    return df_table

def decision_rules_classic(model, attributes):
    """
    Rules IF–THEN dari Rough Set klasik:
    - Ambil equivalence class berdasarkan attributes
    - Kalau keputusan di class itu satu label => CERTAIN rule (confidence 1.0)
    - Kalau campur => POSSIBLE rules per label (confidence = proporsi)
    """
    eq_classes = model.get_group_attributes(attributes)  # list of set(index)
    rules = []

    for group in eq_classes:
        # kondisi (ambil nilai dari satu objek representatif)
        rep = next(iter(group))
        cond = {a: model.df.loc[rep, a] for a in attributes}

        # distribusi keputusan di group
        counts = model.df.loc[list(group), model.decision].value_counts().to_dict()
        total = sum(counts.values())

        # buat rule per label di group
        for label, c in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0]))):
            rules.append({
                "type": "CERTAIN" if len(counts) == 1 else "POSSIBLE",
                "condition": " AND ".join([f"{a}={cond[a]}" for a in attributes]),
                "then": f"{model.decision}={label}",
                "support": total,
                "decision_count": c,
                "confidence": round(c / total, 4),
                "objects": _format_set(group),
            })

    df_rules = pd.DataFrame(rules)
    # urutkan: certain dulu, confidence desc
    df_rules["type_rank"] = df_rules["type"].map({"CERTAIN": 0, "POSSIBLE": 1})
    df_rules = df_rules.sort_values(["type_rank", "confidence", "support"], ascending=[True, False, False]).drop(columns=["type_rank"])

    print("\n=== DECISION RULES (CLASSIC) ===")
    print(df_rules[["type","condition","then","support","confidence"]].head(20).to_string(index=False))
    return df_rules

def decision_rules_vprs(model_vprs, attributes):
    """
    Rules IF–THEN ala VPRS:
    Untuk setiap equivalence class E dan label keputusan d:
      inclusion_degree = |E ∩ D_d| / |E|
    - CERTAIN (Lower) kalau inclusion_degree >= beta
    - POSSIBLE (Upper) kalau inclusion_degree > alpha, alpha = 1 - beta
    """
    beta = model_vprs.beta
    alpha = 1 - beta

    eq_classes = model_vprs.get_group_attributes(attributes)
    group_dec = model_vprs.get_group_decision()

    rules = []
    for group in eq_classes:
        rep = next(iter(group))
        cond = {a: model_vprs.df.loc[rep, a] for a in attributes}

        for label, Dset in group_dec.items():
            inter = group.intersection(Dset)
            inc = len(inter) / len(group)

            rtype = None
            if inc >= beta:
                rtype = "CERTAIN"
            elif inc > alpha:
                rtype = "POSSIBLE"

            if rtype:
                rules.append({
                    "type": rtype,
                    "condition": " AND ".join([f"{a}={cond[a]}" for a in attributes]),
                    "then": f"{model_vprs.decision}={label}",
                    "support": len(group),
                    "match_count": len(inter),
                    "inclusion_degree": round(inc, 4),
                    "objects": _format_set(group),
                })

    df_rules = pd.DataFrame(rules)
    if len(df_rules) == 0:
        print("\n=== DECISION RULES (VPRS) ===")
        print("Tidak ada rule yang lolos threshold beta/alpha.")
        return df_rules

    df_rules["type_rank"] = df_rules["type"].map({"CERTAIN": 0, "POSSIBLE": 1})
    df_rules = df_rules.sort_values(["type_rank","inclusion_degree","support"], ascending=[True, False, False]).drop(columns=["type_rank"])

    print("\n=== DECISION RULES (VPRS) ===")
    print(df_rules[["type","condition","then","support","inclusion_degree"]].head(20).to_string(index=False))
    return df_rules

# ============================================================
# CARA PAKAI (letakkan setelah kamu bikin model1 dan model2)
# ============================================================
# model1 = RoughSet("bmkg_model.csv", "RR")
# model2 = VariablePrecisionRoughSet("bmkg_model.csv", "RR", 0.6)

# 1) Tabel lower/upper untuk Rough Set klasik
approx_classic = make_approx_table(model1, model1.attrs, title="Rough Set Classic")
# 2) Tabel lower/upper untuk VPRS
approx_vprs = make_approx_table(model2, model2.attrs, title=f"VPRS beta={model2.beta}")

# 3) Decision rules (classic)
rules_classic = decision_rules_classic(model1, model1.attrs)

# 4) Decision rules (VPRS)
rules_vprs = decision_rules_vprs(model2, model2.attrs)

# 5) (Opsional) simpan ke CSV biar bisa ditempel ke laporan
approx_classic.to_csv("approx_classic.csv", index=False)
approx_vprs.to_csv("approx_vprs.csv", index=False)
rules_classic.to_csv("rules_classic.csv", index=False)
rules_vprs.to_csv("rules_vprs.csv", index=False)

print("\nSaved: approx_classic.csv, approx_vprs.csv, rules_classic.csv, rules_vprs.csv")
