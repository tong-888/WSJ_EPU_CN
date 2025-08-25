"""
WSJ EPU-CN 完整分析流水线
=========================

功能概述：
基于华尔街日报(WSJ)新闻数据，构建中国经济政策不确定性(EPU)指数，
并进行经济计量分析，最终生成论文结果摘要。

主要流程：
1. EPU指数构建 - 从新闻文本数据中识别EPU相关内容，构建日度指数
2. 核心模型分析 - 使用EPU指数预测汇率波动，进行回归和样本外检验
3. 结果打包 - 汇总关键表格和图表，生成论文摘要

技术特点：
- 采用经验贝叶斯收缩方法平滑指数波动
- 使用HAC标准误进行稳健统计推断
- 实施多种样本外预测性能评估
- 分阶段分析汇率制度变化的影响

输入数据：
- data/news_tokens.csv: 预分词的WSJ新闻数据
- data/USDCNY_daily.csv: 美元/人民币汇率数据
- data/DXY_daily.csv: 美元指数数据(可选)
- data/VIX_daily.csv: VIX恐慌指数数据(可选)

输出结果：
- results/epu_cn/: EPU指数文件
- results/tables/: 回归和统计检验结果表格
- results/figures/: 时间序列图和系数图
- results/_paper_bundle/: 论文摘要和关键结果
"""

print("WSJ EPU-CN 完整分析流水线开始执行")
print("=" * 80)

# ===============================================================================
# 第一阶段：EPU指数构建
# ===============================================================================
print("\n== 第一阶段：构建EPU指数 ==")

# 导入必要的库
import os, json, math
import pandas as pd
import numpy as np
from tqdm import tqdm  # 用于显示进度条
import matplotlib.pyplot as plt

# 配置中文显示，解决matplotlib中文乱码问题
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ───────────────────────────────────────────────────────────────────────────
# 文件路径配置
# ───────────────────────────────────────────────────────────────────────────

# 输入数据文件路径(必须包含date和tokens列)
NEWS_PATH = "data/news_tokens.csv"

# 输出目录路径
OUT_DIR   = "results/epu_cn"      # EPU指数结果目录
FIG_DIR   = "results/figures"     # 图表输出目录  
META_DIR  = "results/meta"        # 元数据和质量报告目录

# 创建输出目录(如果不存在)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(META_DIR, exist_ok=True)

# 具体输出文件路径
OUT_FILE  = os.path.join(OUT_DIR, "daily_epu_cn.csv")          # 主要输出：日度EPU指数
META_FILE = os.path.join(META_DIR, "epu_build_meta.json")      # 构建元数据
DQ_FILE   = os.path.join(META_DIR, "dq_report.json")           # 数据质量报告
FIG_PATH  = os.path.join(FIG_DIR, "epu_cn_timeseries_all.png") # EPU时间序列图

# ───────────────────────────────────────────────────────────────────────────
# EPU指数构建参数配置
# ───────────────────────────────────────────────────────────────────────────

# 基准期设置：用于指数标度化，使基准期均值=100
BASELINE_START = "2005-01-01"  # 基准期起始日期
BASELINE_END   = "2014-12-31"  # 基准期结束日期

# 数据质量报告参数：标记低于此阈值的天数
REPORT_N_MIN   = 10            # 单日文章数阈值

# 数据平滑处理开关
APPLY_WINSOR   = True          # 是否应用Winsorize处理极端值
WINSOR_LO, WINSOR_HI = 0.01, 0.99  # Winsorize处理的上下分位数
ADD_TRAILING_MA7 = True        # 是否计算和添加 7 日移动平均

# 经验贝叶斯收缩参数：m值越大，先验信念越强，收缩程度越高
EB_PRIOR_M = 10.0              # 先验强度参数

# ───────────────────────────────────────────────────────────────────────────
# EPU三大类别词典定义：E(经济) + P(政策) + U(不确定性)
# ───────────────────────────────────────────────────────────────────────────
# EPU指数认定一篇文章为EPU相关，当且仅当它同时包含E、P、U三类词汇中的至少一个

# E：经济类词汇 - 涵盖宏观经济、金融市场、贸易等领域
E = {
    "economy","economic","macro","gdp","growth","inflation","deflation","employment","unemployment",
    "industry","investment","consumption","trade","exports","imports","credit","banking",
    "exchange_rate","currency","yuan","renminbi","fx","foreign_exchange","capital","balance_of_payments"
}

# P：政策类词汇 - 涵盖政府政策、监管机构、贸易政策等
P = {
    "policy","policies","regulation","regulatory","central_bank","people's_bank_of_china","pboc",
    "federal_reserve","fed","treasury","state_council","tariff","tariffs","quota","sanction","sanctions",
    "export_control","blacklist","entity_list","subsidy","stimulus","fiscal","monetary","capital_control",
    "capital_controls","peg","band","fixing","daily_fix","cny_fixing","devaluation","convertibility"
}

# U：不确定性类词汇 - 涵盖风险、冲突、不稳定性等
U = {
    "uncertainty","uncertain","unpredictable","volatility","ambiguity","ambiguous",
    "risk","risks","concern","concerns","dispute","disputes","conflict","conflicts","tension","tensions",
    "shock","shocks","turmoil","instability","crisis","crises"
}

# ───────────────────────────────────────────────────────────────────────────
# 数据加载与预处理
# ───────────────────────────────────────────────────────────────────────────

# 读取预处理后的新闻数据
df = pd.read_csv(NEWS_PATH)

# 校验数据格式：确保必需的列存在
if "date" not in df.columns or "tokens" not in df.columns:
    raise ValueError("输入文件 news_tokens.csv 必须包含 'date' 和 'tokens' 列。")

# 数据标准化处理
df["date"] = pd.to_datetime(df["date"])          # 日期列转为datetime类型
df = df.sort_values("date").reset_index(drop=True) # 按日期排序
df["tokens"] = df["tokens"].astype("string").fillna("") # tokens列转为字符串并填充空值
n_docs = len(df)  # 记录文档总数

# 输出数据概况
print(f"开始计算（样本量：{n_docs:,} 篇，日期 {df['date'].min().date()} — {df['date'].max().date()}）")

# ───────────────────────────────────────────────────────────────────────────
# 文章级EPU识别算法
# ───────────────────────────────────────────────────────────────────────────
# 核心思想：一篇文章被认为EPU相关，当且仅当它同时包含E、P、U三类词汇

# 导入defaultdict用于高效计数
from collections import defaultdict
total_by_day = defaultdict(int)  # 存储每日总文章数
hit_by_day   = defaultdict(int)  # 存储每日EPU命中文章数

# 将词典转为frozenset提高集合交集运算效率
E_fs, P_fs, U_fs = frozenset(E), frozenset(P), frozenset(U)

# 遍历每篇文章，进行EPU识别
for row in tqdm(df.itertuples(index=False), total=n_docs):
    d = row.date                    # 获取文章日期
    s = set(row.tokens.split())     # 将文章分词结果转为集合
    total_by_day[d] += 1            # 更新当日总文章数
    
    # EPU识别核心逻辑：检查是否同时包含E、P、U三类词汇
    if (s & E_fs) and (s & P_fs) and (s & U_fs):
        hit_by_day[d] += 1          # 如果是，则更新EPU命中数

# ───────────────────────────────────────────────────────────────────────────
# 每日EPU指数构建
# ───────────────────────────────────────────────────────────────────────────

# 步骤1：聚合生成每日数据表
daily = pd.DataFrame({"date": pd.to_datetime(sorted(set(total_by_day.keys())))})
daily["articles_total"] = daily["date"].map(lambda x: total_by_day.get(x, 0))  # 每日总文章数
daily["articles_hit"]   = daily["date"].map(lambda x: hit_by_day.get(x, 0))    # 每日EPU命中数

# 步骤2：计算朴素命中率(仅用于对比分析)
daily["share_naive"] = np.where(
    daily["articles_total"] > 0,
    daily["articles_hit"] / daily["articles_total"],  # 简单的命中率 = 命中数/总数
    np.nan  # 如果当日无文章，设为NaN
)

# 步骤3：应用经验贝叶斯收缩方法
# 首先计算基准期内的总体命中率作为先验知识
mask_B_all = (daily["date"] >= BASELINE_START) & (daily["date"] <= BASELINE_END) & (daily["articles_total"] > 0)
if mask_B_all.sum() == 0:
    raise RuntimeError("基准期内无有效新闻数据，无法计算先验命中率 π_B。请检查数据覆盖或调整基准期。")

# 计算基准期内的先验命中率π_B
pi_B = daily.loc[mask_B_all, "articles_hit"].sum() / daily.loc[mask_B_all, "articles_total"].sum()

# 根据先验强度m和先验命中率π_B，计算Beta分布的伪计数
alpha, beta = EB_PRIOR_M * pi_B, EB_PRIOR_M * (1.0 - pi_B)

# 计算经过贝叶斯平滑后的每日命中率(最终指数的核心)
daily["share_eb"] = np.where(
    daily["articles_total"] > 0,
    (daily["articles_hit"] + alpha) / (daily["articles_total"] + alpha + beta),  # 贝叶斯平滑公式
    np.nan
)

# ───────────────────────────────────────────────────────────────────────────
# 指数标度化与平滑处理
# ───────────────────────────────────────────────────────────────────────────

# 使用经过贝叶斯平滑的share_eb作为标度化的基础
share_for_scaling = daily["share_eb"].copy()

# 步骤1：可选的Winsorize处理，减轻极端值对指数的影响
if APPLY_WINSOR:
    qlo, qhi = share_for_scaling.quantile([WINSOR_LO, WINSOR_HI])  # 计算分位数
    share_for_scaling = share_for_scaling.clip(lower=qlo, upper=qhi)  # 截尾处理

# 步骤2：指数标度化，使基准期均值=100
mean_share_B_eb = share_for_scaling[(daily["date"] >= BASELINE_START) & (daily["date"] <= BASELINE_END)].mean()
if pd.isna(mean_share_B_eb) or mean_share_B_eb <= 0:
    mean_share_B_eb = share_for_scaling.mean()  # 如果基准期均值无效，回退到全样本均值
    print("注意：基准期均值不可用，已回退为 share_eb 全样本均值。  ")

# 计算最终的EPU指数（基准期=100）
daily["epu_cn_raw"] = 100.0 * share_for_scaling / mean_share_B_eb

# 步骤3：可选的移动平均平滑
if ADD_TRAILING_MA7:
    daily["epu_cn_ma7"] = daily["epu_cn_raw"].rolling(window=7, min_periods=1).mean()

# 步骤4：计算基于朴素比例的对照指数（仅用于研究和比较）
mean_share_B_naive = daily.loc[mask_B_all, "share_naive"].mean()
if not pd.isna(mean_share_B_naive) and mean_share_B_naive > 0:
    daily["epu_cn_raw_naive"] = 100.0 * daily["share_naive"] / mean_share_B_naive

# 步骤5：结果排序与保存
daily = daily.sort_values("date").reset_index(drop=True)
daily.to_csv(OUT_FILE, index=False)  # 保存主要输出文件

dq = {
    "date_range": [str(daily["date"].min().date()), str(daily["date"].max().date())],
    "n_days": int(len(daily)),
    "n_docs": int(n_docs),
    "articles_total_stats": {
        "mean": float(daily["articles_total"].mean()),
        "p25": float(daily["articles_total"].quantile(0.25)),
        "p50": float(daily["articles_total"].quantile(0.50)),
        "p75": float(daily["articles_total"].quantile(0.75)),
        "p95": float(daily["articles_total"].quantile(0.95)),
        "n_days_lt_10": int((daily["articles_total"] < REPORT_N_MIN).sum()),
        "share_days_lt_10": float(((daily["articles_total"] < REPORT_N_MIN).mean()))
    },
    "share_eb_stats": {
        "mean": float(daily["share_eb"].mean()),
        "p1": float(daily["share_eb"].quantile(0.01)),
        "p50": float(daily["share_eb"].quantile(0.50)),
        "p99": float(daily["share_eb"].quantile(0.99))
    },
    "pi_B": float(pi_B),
    "EB_prior_m": float(EB_PRIOR_M),
    "baseline_mean_share_for_EPU": float(mean_share_B_eb),
    "winsor": {"enable": APPLY_WINSOR, "low": WINSOR_LO, "high": WINSOR_HI},
    "has_epu_naive": bool("epu_cn_raw_naive" in daily.columns)
}
with open(DQ_FILE, "w", encoding="utf-8") as f:
    json.dump(dq, f, ensure_ascii=False, indent=2)

meta = {
    "baseline": {"start": BASELINE_START, "end": BASELINE_END},
    "lexicon_sizes": {"E": len(E), "P": len(P), "U": len(U)},
    "paths": {"news_tokens": NEWS_PATH, "out_daily_epu": OUT_FILE},
    "notes": "EPU uses EB-smoothed share_eb with winsor, scaled to 2005–2014 mean=100."
}
with open(META_FILE, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print(f"\n== 运行完成 ==")
print(f"输出：{OUT_FILE}")
print(f"质量报告：{DQ_FILE}")
print(f"元信息：{META_FILE}")
print(f"样本范围：{dq['date_range'][0]} — {dq['date_range'][1]}")
print(f"基准期 π_B（命中率）= {dq['pi_B']:.6f}，EPU 基准均值 = {dq['baseline_mean_share_for_EPU']:.6f}")

events = [
    ("1994-01-01","1994并轨"),
    ("2005-07-21","首次汇改"),
    ("2015-08-11","8·11"),
    ("2018-07-06","关税战首轮")
]

plt.figure(figsize=(12,4))
plt.plot(daily["date"], daily["epu_cn_raw"], label="EPU-CN (EB, raw)")
if "epu_cn_ma7" in daily.columns:
    plt.plot(daily["date"], daily["epu_cn_ma7"], label="MA7")

for ds, lab in events:
    d = pd.to_datetime(ds)
    if (d >= daily["date"].min()) and (d <= daily["date"].max()):
        plt.axvline(d, linestyle="--", alpha=0.6)
        plt.text(d, plt.ylim()[1]*0.9, lab, rotation=90, va="top", ha="right", fontsize=8)

plt.title("EPU-CN (WSJ China) — 1984–2025 全样本（EB 收缩，baseline=2005–2014）")
plt.xlabel("Date"); plt.ylabel("Index (baseline=100)")
plt.legend(); plt.tight_layout()
plt.savefig(FIG_PATH, dpi=150); plt.close()

print(f"[图] 已生成：{FIG_PATH}")

print("== 第一阶段：EPU指数构建完成 ==")

# ===============================================================================
# 第二阶段：核心模型分析
# ===============================================================================
# 功能概述：
# 1. 主回归分析：使用EPU指数预测汇率波动，采用HAC标准误
# 2. 样本外预测：扩展窗口方法进行预测性能评估
# 3. 分阶段分析：研究不同汇率制度期间的EPU效应差异
# 4. 事件窗分析：分析重大政策事件对汇率波动的影响
print("\n== 第二阶段：核心模型分析 ==")

# 导入统计分析所需的库
import statsmodels.api as sm  # 用于回归分析
from scipy.stats import norm   # 用于统计检验

# ───────────────────────────────────────────────────────────────────────────
# 数据路径配置和数据加载
# ───────────────────────────────────────────────────────────────────────────

EPU_PATH    = "results/epu_cn/daily_epu_cn.csv"  # EPU指数数据(来自第一阶段)
USDCNY_PATH = "data/USDCNY_daily.csv"            # 美元/人民币汇率数据
DXY_PATH    = "data/DXY_daily.csv"               # 美元指数数据(可选控制变量)
VIX_PATH    = "data/VIX_daily.csv"               # VIX恐慌指数数据(可选控制变量)
TAB_DIR     = "results/tables"                   # 表格输出目录
os.makedirs(TAB_DIR, exist_ok=True)

# 读取EPU指数和汇率数据
epu = pd.read_csv(EPU_PATH, parse_dates=["date"]).sort_values("date")
fx  = pd.read_csv(USDCNY_PATH, parse_dates=["date"]).sort_values("date")

# ───────────────────────────────────────────────────────────────────────────
# 市场变量构建和数据合并
# ───────────────────────────────────────────────────────────────────────────

# 构建市场变量
fx["close"]   = fx["close"].astype(float)       # 确保价格为数值类型
fx["ret"]     = np.log(fx["close"]).diff()      # 计算对数收益率
fx["abs_ret"] = fx["ret"].abs()                 # 计算绝对收益率(波动性代理变量)

use_epu_col = "epu_cn_raw"
if use_epu_col not in epu.columns:
    raise RuntimeError(f"列 {use_epu_col} 不存在，请确认 01 脚本输出。")
df = fx.merge(epu[["date", use_epu_col]], on="date", how="left").rename(columns={use_epu_col: "epu"})
df["epu_lag1"] = df["epu"].shift(1)

def _maybe_read(p):
    if os.path.exists(p):
        z = pd.read_csv(p, parse_dates=["date"])
        cols_lower = {c.lower(): c for c in z.columns}
        vcol = None
        for cand in ["value","close"]:
            if cand in cols_lower:
                vcol = cols_lower[cand]; break
        if vcol is None and "Close" in z.columns:
            vcol = "Close"
        if vcol is None:
            return None
        z = z[["date", vcol]].rename(columns={vcol: os.path.splitext(os.path.basename(p))[0].split("_")[0].lower()})
        return z.sort_values("date")
    return None

dxy = _maybe_read(DXY_PATH)
vix = _maybe_read(VIX_PATH)
if dxy is not None: df = df.merge(dxy, on="date", how="left")
if vix is not None: df = df.merge(vix, on="date", how="left")

for c in ["dxy","vix"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.sort_values("date").reset_index(drop=True)
for c in ["dxy","vix"]:
    if c in df.columns:
        df[c] = df[c].ffill()

STANDARDIZE_CTLS = True
ROLL_WIN = 60
if STANDARDIZE_CTLS:
    for c in ["dxy","vix"]:
        if c in df.columns:
            mu = df[c].rolling(ROLL_WIN, min_periods=20).mean()
            sd = df[c].rolling(ROLL_WIN, min_periods=20).std()
            df[c] = (df[c] - mu) / sd

MAIN_START = pd.Timestamp("2005-07-21")
df_all = df.copy()
df     = df[df["date"] >= MAIN_START].copy()

X_cols = ["epu_lag1"]
if "dxy" in df.columns: X_cols.append("dxy")
if "vix" in df.columns: X_cols.append("vix")
df = df.dropna(subset=["abs_ret"] + X_cols).reset_index(drop=True)

print("NaN 检查：", {k: int(df[k].isna().sum()) for k in ["abs_ret","epu_lag1","dxy","vix"] if k in df.columns})

X = sm.add_constant(df[X_cols].values)
y = df["abs_ret"].values
model = sm.OLS(y, X).fit()

T = len(df)
L = int(math.floor(4 * (T/100.0)**(2.0/9.0)))
if L < 1: L = 1
rob = model.get_robustcov_results(cov_type="HAC", maxlags=L)

out = []
for j, name in enumerate(["const"] + X_cols):
    out.append({
        "term": name,
        "coef": rob.params[j],
        "se_hac": rob.bse[j],
        "t": rob.tvalues[j],
        "p": rob.pvalues[j],
        "T": T,
        "R2_adj": model.rsquared_adj,
        "HAC_lags": L
    })
reg_main_path = os.path.join(TAB_DIR, "reg_main_opt.csv")
pd.DataFrame(out).to_csv(reg_main_path, index=False)
print(f"[表] 主回归：{reg_main_path}")

start_train_end = pd.Timestamp("2012-12-31")
df_oos = df[df["date"] > start_train_end].copy()
if len(df_oos) == 0:
    raise RuntimeError("OOS 样本为空，请检查 start_train_end 设置。")
records = []

for i in range(len(df)):
    if df.loc[i, "date"] <= start_train_end: 
        continue
    train = df.iloc[:i]
    if len(train) < 200: 
        continue

    ybar = train["abs_ret"].mean()

    X_tr = sm.add_constant(train[X_cols].values)
    y_tr = train["abs_ret"].values
    mdl  = sm.OLS(y_tr, X_tr).fit()

    x_oos = [1.0] + [df.loc[i, c] for c in X_cols]
    yhat  = float(np.dot(mdl.params, np.array(x_oos)))
    if yhat < 0: yhat = 0.0

    y_true = float(df.loc[i, "abs_ret"])
    dt     = df.loc[i, "date"]

    records.append({
        "date": dt,
        "y_true": y_true,
        "yhat_mean": ybar,
        "yhat_epu": yhat,
        "ae_mean": abs(y_true - ybar),
        "ae_epu":  abs(y_true - yhat),
        "se_mean": (y_true - ybar)**2,
        "se_epu":  (y_true - yhat)**2
    })

oos = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
oos_path = os.path.join(TAB_DIR, "oos_series_opt.csv")
oos.to_csv(oos_path, index=False)
print(f"[表] OOS 逐日：{oos_path}")

mae_mean = oos["ae_mean"].mean()
mae_epu  = oos["ae_epu"].mean()
rmse_mean= np.sqrt(oos["se_mean"].mean())
rmse_epu = np.sqrt(oos["se_epu"].mean())
improve_mae = (mae_mean - mae_epu) / mae_mean if mae_mean>0 else np.nan

oos_sum = pd.DataFrame({
    "metric": ["MAE","RMSE","MAE_improvement_vs_mean"],
    "mean_only": [mae_mean, rmse_mean, np.nan],
    "epu_model": [mae_epu, rmse_epu, improve_mae]
})
oos_sum_path = os.path.join(TAB_DIR, "oos_summary_opt.csv")
oos_sum.to_csv(oos_sum_path, index=False)
print(f"[表] OOS 汇总：{oos_sum_path}")

d_mae = (oos["ae_mean"] - oos["ae_epu"]).values
d_mse = (oos["se_mean"] - oos["se_epu"]).values
dm_rows = []
for name, d in [("MAE", d_mae), ("MSE", d_mse)]:
    d = d.astype(float)
    Tdm = len(d)
    d_bar = d.mean()
    Ldm = int(math.floor(4 * (Tdm/100.0)**(2.0/9.0)))
    if Ldm < 1: Ldm = 1
    d_center = d - d_bar
    gamma0 = np.dot(d_center, d_center) / Tdm
    var = gamma0
    for k in range(1, Ldm+1):
        cov = np.dot(d_center[k:], d_center[:-k]) / Tdm
        w = 1.0 - k/(Ldm+1.0)
        var += 2.0 * w * cov
    se = math.sqrt(var / Tdm)
    dm_stat = d_bar / se if se > 0 else np.nan
    p_two   = 2 * (1 - norm.cdf(abs(dm_stat))) if not np.isnan(dm_stat) else np.nan
    dm_rows.append({"loss": name, "DM_stat": dm_stat, "p_value": p_two, "HAC_lags": Ldm, "mean_d": d_bar})
dm_path = os.path.join(TAB_DIR, "dm_test_opt.csv")
pd.DataFrame(dm_rows).to_csv(dm_path, index=False)
print(f"[表] DM 检验：{dm_path}")

stages = [
    ("stage0_pre2005",  pd.Timestamp("1984-01-01"), pd.Timestamp("2005-07-20")),
    ("stage1_2005_2015",pd.Timestamp("2005-07-21"), pd.Timestamp("2015-08-10")),
    ("stage2_post2015", pd.Timestamp("2015-08-11"), pd.Timestamp("2019-12-31")),
    ("stage3_2020_plus",pd.Timestamp("2020-01-01"), df_all["date"].max())
]

df_all["epu_lag1"] = df_all["epu"].shift(1)
df_all = df_all.dropna(subset=["abs_ret","epu_lag1"]).reset_index(drop=True)

stage_rows = []
for tag, s, e in stages:
    sub = df_all[(df_all["date"]>=s) & (df_all["date"]<=e)].copy()
    if len(sub) < 200:
        stage_rows.append({"stage": tag, "T": len(sub), "coef_const": np.nan, "se_const": np.nan, "p_const": np.nan,
                           "coef_epu": np.nan, "se_epu": np.nan, "p_epu": np.nan, "R2_adj": np.nan})
        continue
    Xs = sm.add_constant(sub[["epu_lag1"]].values)
    ys = sub["abs_ret"].values
    mdl = sm.OLS(ys, Xs).fit()
    Ls  = int(math.floor(4 * (len(sub)/100.0)**(2.0/9.0)));  Ls = max(Ls,1)
    res = mdl.get_robustcov_results(cov_type="HAC", maxlags=Ls)
    stage_rows.append({
        "stage": tag, "T": len(sub),
        "coef_const": res.params[0], "se_const": res.bse[0], "p_const": res.pvalues[0],
        "coef_epu":   res.params[1], "se_epu":   res.bse[1], "p_epu":   res.pvalues[1],
        "R2_adj": mdl.rsquared_adj, "HAC_lags": Ls
    })

stage_path = os.path.join(TAB_DIR, "reg_stage4_opt.csv")
pd.DataFrame(stage_rows).to_csv(stage_path, index=False)
print(f"[表] 分期回归（四段）：{stage_path}")

coef_fig = os.path.join(FIG_DIR, "coef_epu_by_stage4_opt.png")
st = pd.read_csv(stage_path)
plt.figure(figsize=(7,4))
xs = np.arange(len(st))
coef = st["coef_epu"].values
se   = st["se_epu"].values
ci95 = 1.96 * se
plt.bar(xs, coef, width=0.6)
plt.errorbar(xs, coef, yerr=ci95, fmt="none", capsize=4)
plt.xticks(xs, st["stage"].tolist(), rotation=15)
plt.ylabel("Coefficient on EPU(t-1)  (abs_ret)")
plt.title("EPU → 次日波动 系数（四段，HAC 95% CI）")
plt.tight_layout(); plt.savefig(coef_fig, dpi=150); plt.close()
print(f"[图] 阶段系数：{coef_fig}")

events = [
    ("1994-01-01","并轨"),
    ("2005-07-21","首次汇改"),
    ("2015-08-11","8·11"),
    ("2018-07-06","关税战首轮")
]
W = 10
ks = list(range(-W, W+1))

df_ev = df_all[["date","abs_ret","epu"]].dropna().reset_index(drop=True)
date_to_idx = {d:i for i,d in enumerate(df_ev["date"].tolist())}

series_abs, series_epu, used = [], [], []
for ds, lab in events:
    d0 = pd.Timestamp(ds)
    if d0 not in date_to_idx:
        for off in [0,1,-1,2,-2]:
            d1 = d0 + pd.Timedelta(days=off)
            if d1 in date_to_idx:
                d0 = d1; break
        if d0 not in date_to_idx: 
            print(f"跳过事件：{ds}（附近无交易日）")
            continue
    idx = date_to_idx[d0]
    if idx - W < 0 or idx + W >= len(df_ev):
        print(f"跳过事件：{ds}（窗口越界）")
        continue
    sub = df_ev.iloc[idx-W:idx+W+1].copy().reset_index(drop=True)
    series_abs.append(sub["abs_ret"].values)
    series_epu.append(sub["epu"].values)
    used.append(f"{str(pd.Timestamp(ds).date())}")

if len(series_abs) > 0:
    arr_abs = np.vstack(series_abs)
    arr_epu = np.vstack(series_epu)
    mean_abs = np.nanmean(arr_abs, axis=0)
    mean_epu = np.nanmean(arr_epu, axis=0)
    ev_df = pd.DataFrame({"k": ks, "mean_abs_ret": mean_abs, "mean_epu_raw": mean_epu, "events_used": len(used)})
    ev_path = os.path.join(TAB_DIR, "event_window_mean_opt.csv")
    ev_df.to_csv(ev_path, index=False)
    print(f"[表] 事件窗均值：{ev_path}；使用事件数：{len(used)}")
    f1 = os.path.join(FIG_DIR, "event_mean_absret_opt.png")
    plt.figure(figsize=(8,3.5)); plt.plot(ks, mean_abs); plt.axvline(0, ls="--"); 
    plt.title("Event window avg |Δlog(USDCNY)|  (±10d)"); plt.xlabel("k"); plt.ylabel("mean |ret|")
    plt.tight_layout(); plt.savefig(f1, dpi=150); plt.close()
    print(f"[图] {f1}")
    f2 = os.path.join(FIG_DIR, "event_mean_epu_opt.png")
    plt.figure(figsize=(8,3.5)); plt.plot(ks, mean_epu); plt.axvline(0, ls="--");
    plt.title("Event window avg EPU-CN (raw)  (±10d)"); plt.xlabel("k"); plt.ylabel("mean EPU")
    plt.tight_layout(); plt.savefig(f2, dpi=150); plt.close()
    print(f"[图] {f2}")
else:
    print("事件窗：无可用事件（可能越界或数据缺失）")

print("\n== 摘要 ==")
print(f"主回归样本量 T = {T}，HAC lags = {L}，R2_adj = {model.rsquared_adj:.6f}")
i_epu = 1
print(f"coef(epu_lag1) = {rob.params[i_epu]:.6e}, se(HAC) = {rob.bse[i_epu]:.6e}, t = {rob.tvalues[i_epu]:.3f}, p = {rob.pvalues[i_epu]:.3g}")
print(f"OOS: MAE mean={mae_mean:.6f}, epu={mae_epu:.6f}, improve={improve_mae*100:.2f}% ; RMSE mean={rmse_mean:.6f}, epu={rmse_epu:.6f}")
print(f"DM(MAE): stat={dm_rows[0]['DM_stat']:.3f}, p={dm_rows[0]['p_value']:.3g} ; DM(MSE): stat={dm_rows[1]['DM_stat']:.3f}, p={dm_rows[1]['p_value']:.3g}")
print("分期系数见 reg_stage4_opt.csv；若 stage0 不显著而 stage2 显著，为叙事加分。")

print("== 第二阶段：核心模型分析完成 ==")

# ===============================================================================
# 第三阶段：结果打包和论文摘要生成  
# ===============================================================================
# 功能概述：
# 1. 收集所有关键表格和图表到统一目录
# 2. 读取关键数字并生成结构化的论文摘要
# 3. 为研究者提供一站式的结果查看和使用
print("\n== 第三阶段：结果打包 ==")

# 导入文件操作库
import shutil

# ───────────────────────────────────────────────────────────────────────────
# 目录配置和文件收集
# ───────────────────────────────────────────────────────────────────────────

ROOT = "."
TAB = "results/tables"            # 表格源目录
FIG = "results/figures"           # 图表源目录
BUNDLE = "results/_paper_bundle"  # 打包目标目录
os.makedirs(BUNDLE, exist_ok=True)

# 定义需要收集的关键文件列表
tables_want = [  # 需要的表格文件
    "reg_main_opt.csv",           # 主回归结果
    "oos_summary_opt.csv",        # 样本外预测汇总
    "oos_series_opt.csv",         # 样本外预测逐日结果
    "dm_test_opt.csv",            # Diebold-Mariano检验结果
    "reg_stage4_opt.csv",         # 分阶段回归结果
    "event_window_mean_opt.csv",  # 事件窗分析结果
]
figs_want = [    # 需要的图表文件
    "epu_cn_timeseries_all.png",     # EPU时间序列图
    "coef_epu_by_stage4_opt.png",    # 分阶段系数图
    "event_mean_absret_opt.png",     # 事件窗收益率图
    "event_mean_epu_opt.png",        # 事件窗EPU图
]

# 执行文件复制操作(只复制存在的文件)
for fn in tables_want:
    src = os.path.join(TAB, fn)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(BUNDLE, fn))
for fn in figs_want:
    src = os.path.join(FIG, fn)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(BUNDLE, fn))

# ───────────────────────────────────────────────────────────────────────────
# 论文摘要生成：读取关键结果数字并生成结构化摘要
# ───────────────────────────────────────────────────────────────────────────

# 初始化摘要内容列表
lines = []
lines.append("== EPU-CN (WSJ China) → USDCNY 波动  — 论文摘要（最小可用版）==")
lines.append("")

reg_main_path = os.path.join(TAB, "reg_main_opt.csv")
if os.path.exists(reg_main_path):
    reg = pd.read_csv(reg_main_path)
    row = reg[reg["term"]=="epu_lag1"].iloc[0]
    beta = float(row["coef"]); se = float(row["se_hac"]); t = float(row["t"]); p = float(row["p"])
    R2  = float(row["R2_adj"])
    lines.append("[主回归] abs_ret_t ~ const + EPU_{t-1} (HAC)")
    lines.append(f"- coef(EPU_{{t-1}}) = {beta:.6e}, se = {se:.6e}, t = {t:.3f}, p = {p:.3g}, R2_adj = {R2:.4f}")
    lines.append(f"- 解释：EPU 上升 100 点 → 次日 |Δln(USDCNY)| 增加约 {beta*100:.6f}")
    lines.append("")

oos_sum_path = os.path.join(TAB, "oos_summary_opt.csv")
dm_path = os.path.join(TAB, "dm_test_opt.csv")
if os.path.exists(oos_sum_path):
    oos = pd.read_csv(oos_sum_path)
    mae_mean = float(oos.loc[oos["metric"]=="MAE","mean_only"].iloc[0])
    mae_epu  = float(oos.loc[oos["metric"]=="MAE","epu_model"].iloc[0])
    rmse_mean= float(oos.loc[oos["metric"]=="RMSE","mean_only"].iloc[0])
    rmse_epu = float(oos.loc[oos["metric"]=="RMSE","epu_model"].iloc[0])
    improv   = float(oos.loc[oos["metric"]=="MAE_improvement_vs_mean","epu_model"].iloc[0]) * 100
    lines.append("[样本外（扩展窗口）]")
    lines.append(f"- MAE: mean={mae_mean:.6f} → epu={mae_epu:.6f}（改进 {improv:.2f}%）")
    lines.append(f"- RMSE: mean={rmse_mean:.6f} → epu={rmse_epu:.6f}")
if os.path.exists(dm_path):
    dm = pd.read_csv(dm_path)
    row_mae = dm[dm["loss"]=="MAE"].iloc[0]
    row_mse = dm[dm["loss"]=="MSE"].iloc[0]
    lines.append(f"- DM(MAE): stat={row_mae['DM_stat']:.3f}, p={row_mae['p_value']:.3g} ; DM(MSE): stat={row_mse['DM_stat']:.3f}, p={row_mse['p_value']:.3g}")
    lines.append("")

stg_path = os.path.join(TAB, "reg_stage4_opt.csv")
if os.path.exists(stg_path):
    stg = pd.read_csv(stg_path)
    def pick(tag):
        r = stg[stg["stage"]==tag]
        if len(r)==0: return None
        r = r.iloc[0]
        return float(r.get("coef_epu", np.nan)), float(r.get("p_epu", np.nan)), int(r.get("T", 0))
    r0 = pick("stage0_pre2005")
    r1 = pick("stage1_2005_2015")
    r2 = pick("stage2_post2015")
    r3 = pick("stage3_2020_plus")
    lines.append("[分阶段（四段）系数：EPU_{t-1} → |ret|]")
    if r0: lines.append(f"- 1984–2005-07-20: coef={r0[0]:.6e}, p={r0[1]:.3g}, T={r0[2]}")
    if r1: lines.append(f"- 2005-07-21–2015-08-10: coef={r1[0]:.6e}, p={r1[1]:.3g}, T={r1[2]}")
    if r2: lines.append(f"- 2015-08-11–2019-12-31: coef={r2[0]:.6e}, p={r2[1]:.3g}, T={r2[2]}")
    if r3: lines.append(f"- 2020-01-01–样本末: coef={r3[0]:.6e}, p={r3[1]:.3g}, T={r3[2]}")
    lines.append("")

ev_path = os.path.join(TAB, "event_window_mean_opt.csv")
if os.path.exists(ev_path):
    ev = pd.read_csv(ev_path)
    pre = ev[(ev["k"]>=-10)&(ev["k"]<=-1)]
    base_abs = float(np.nanmean(pre["mean_abs_ret"])) if len(pre)>0 else np.nan
    base_epu = float(np.nanmean(pre["mean_epu_raw"])) if len(pre)>0 else np.nan
    k0_abs   = float(ev.loc[ev["k"]==0, "mean_abs_ret"].iloc[0]) if (ev["k"]==0).any() else np.nan
    k1_epu   = float(ev.loc[ev["k"]==1, "mean_epu_raw"].iloc[0]) if (ev["k"]==1).any() else np.nan
    n_used   = int(ev["events_used"].iloc[0]) if "events_used" in ev.columns else int(np.nan)
    ch_abs = (k0_abs/base_abs - 1.0)*100.0 if base_abs>0 else np.nan
    ch_epu = (k1_epu/base_epu - 1.0)*100.0 if base_epu>0 else np.nan
    lines.append("[事件窗（±10日，均值）]")
    lines.append(f"- 使用事件数：{n_used}；事件日 |ret|：{k0_abs:.6f}（较前窗均值变化 {ch_abs:.1f}%）")
    lines.append(f"- EPU（k=+1）：{k1_epu:.2f}（较前窗均值变化 {ch_epu:.1f}%）")
    lines.append("")

lines.append("方法要点：EPU 由 WSJ 中国新闻的 E∩P∩U 同时命中构成；采用经验贝叶斯收缩 + 基准期(2005–2014)标度；主样本自 2005-07-21 起，1984–2005 为安慰剂。")
with open(os.path.join(BUNDLE, "README.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

# ───────────────────────────────────────────────────────────────────────────
# 打包完成，输出结果概览
# ───────────────────────────────────────────────────────────────────────────
print("== 打包完成 ==")
print(f"输出目录：{BUNDLE}")
for fn in os.listdir(BUNDLE):
    print(" -", fn)

print("== 第三阶段：结果打包完成 ==")

# ===============================================================================
# 流水线执行完成
# ===============================================================================
print("\n" + "=" * 80)
print("WSJ EPU-CN 完整分析流水线执行完成")
print("=" * 80)

# 总结：
# 1. 成功构建了基于WSJ新闻的中国经济政策不确定性(EPU)指数
# 2. 完成了EPU指数对汇率波动的预测性分析
# 3. 生成了包含关键结果的论文摘要，为后续研究提供参考