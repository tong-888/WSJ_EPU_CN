# fetch_yahoo_data.py
# 目标：从Yahoo Finance获取DXY（美元指数）和VIX（波动率指数）数据
# 输出：DXY_daily.csv 和 VIX_daily.csv，格式与项目要求一致

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# 检查和安装yfinance
print("检查yfinance包...")
try:
    import yfinance as yf
    print("✓ yfinance 已安装")
except ImportError:
    print("✗ 需要安装 yfinance")
    print("请手动运行: pip install yfinance")
    print("\n备选方案：")
    print("1. 手动从Yahoo Finance下载数据")
    print("2. 使用其他数据源如FRED, Alpha Vantage等")
    import sys
    sys.exit(1)

# 输出目录 - 使用绝对路径确保正确
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
os.makedirs(DATA_DIR, exist_ok=True)
print(f"数据输出目录: {DATA_DIR}")

# Yahoo Finance 股票代码
DXY_SYMBOL = "DX-Y.NYB"  # 美元指数期货
VIX_SYMBOL = "^VIX"      # VIX 波动率指数

# 时间范围（尽可能获取最早的数据）
# VIX从1990年开始有数据，DXY从1980年代就有期货数据
START_DATE = "1980-01-01"  # 设置很早的起始时间
END_DATE = datetime.now().strftime("%Y-%m-%d")

# 备用起始时间，如果太早的数据获取失败则依次尝试
FALLBACK_DATES = [
    "1980-01-01",  # 最早尝试
    "1985-01-01",  # DXY期货更稳定的时期
    "1990-01-01",  # VIX开始时期
    "1995-01-01",  # 更保守的选择
]

print(f"开始获取数据，时间范围：{START_DATE} 到 {END_DATE}")

def fetch_and_save_data(symbol, filename, data_name):
    """
    获取Yahoo Finance数据并保存为CSV
    尝试多个起始时间以获取最早可用的数据
    
    Parameters:
    - symbol: Yahoo Finance股票代码
    - filename: 输出文件名
    - data_name: 数据描述（用于日志）
    """
    print(f"\n正在获取 {data_name} 数据 ({symbol})...")
    
    best_data = None
    best_start_date = None
    
    # 尝试不同的起始时间，从最早开始
    for start_date in FALLBACK_DATES:
        try:
            print(f"  尝试获取从 {start_date} 开始的数据...")
            
            ticker = yf.Ticker(symbol)
            data = ticker.history(start=start_date, end=END_DATE, auto_adjust=True, back_adjust=True)
            
            print(f"    原始数据形状: {data.shape}")
            
            if not data.empty:
                # 处理数据格式
                df = data.reset_index()[['Date', 'Close']].copy()
                df.columns = ['date', 'close']
                df['date'] = df['date'].dt.strftime('%Y-%m-%d')
                df['close'] = df['close'].round(4)
                
                # 移除缺失值
                df = df.dropna()
                
                if len(df) > 0:
                    actual_start = df['date'].iloc[0]
                    actual_end = df['date'].iloc[-1]
                    print(f"    ✓ 成功获取 {len(df)} 个数据点 ({actual_start} 到 {actual_end})")
                    
                    # 如果这批数据比之前的更好（更多数据或更早的开始时间），则保留
                    if (best_data is None or 
                        len(df) > len(best_data) or 
                        (len(df) == len(best_data) and actual_start < best_data['date'].iloc[0])):
                        
                        best_data = df.copy()
                        best_start_date = start_date
                        print(f"    → 更新为最优数据集")
                    
                    # 如果获取数据超过一定量，可以停止尝试更早的日期
                    if len(df) > 8000:  # 大于30年的数据
                        print(f"    → 数据量充足，停止尝试")
                        break
                else:
                    print(f"    ✗ 处理后数据为空")
            else:
                print(f"    ✗ 原始数据为空")
                
        except Exception as e:
            print(f"    ✗ 获取失败: {str(e)}")
            continue
    
    # 保存最优数据
    if best_data is not None:
        output_path = os.path.join(DATA_DIR, filename)
        best_data.to_csv(output_path, index=False)
        
        print(f"\n✓ {data_name} 数据获取成功")
        print(f"  - 文件路径: {output_path}")
        print(f"  - 数据范围: {best_data['date'].iloc[0]} 到 {best_data['date'].iloc[-1]}")
        print(f"  - 数据点数: {len(best_data):,} 个交易日")
        print(f"  - 最早数据起始于: {best_start_date}")
        print(f"  - 最新价格: {best_data['close'].iloc[-1]}")
        print(f"  - 数据范围: {best_data['close'].min():.2f} - {best_data['close'].max():.2f}")
        
        return True
    else:
        print(f"\n✗ {data_name} 数据获取失败：所有起始时间都无法获取数据")
        return False

# 获取DXY数据
dxy_success = fetch_and_save_data(DXY_SYMBOL, "DXY_daily.csv", "美元指数 (DXY)")

# 获取VIX数据  
vix_success = fetch_and_save_data(VIX_SYMBOL, "VIX_daily.csv", "波动率指数 (VIX)")

# 结果汇总
print(f"\n== 数据获取完成 ==")
if dxy_success:
    print("✓ DXY_daily.csv - 美元指数数据已保存")
else:
    print("✗ DXY 数据获取失败")

if vix_success:
    print("✓ VIX_daily.csv - 波动率指数数据已保存") 
else:
    print("✗ VIX 数据获取失败")

if dxy_success and vix_success:
    print("\n所有数据获取成功！现在可以运行主分析脚本了。")
    
    # 简单数据质量检查
    try:
        dxy = pd.read_csv(os.path.join(DATA_DIR, "DXY_daily.csv"))
        vix = pd.read_csv(os.path.join(DATA_DIR, "VIX_daily.csv"))
        
        print(f"\n数据质量检查：")
        print(f"DXY: {len(dxy)} 行, 最小值={dxy['close'].min():.2f}, 最大值={dxy['close'].max():.2f}")
        print(f"VIX: {len(vix)} 行, 最小值={vix['close'].min():.2f}, 最大值={vix['close'].max():.2f}")
        
    except Exception as e:
        print(f"数据质量检查失败: {e}")

else:
    print("\n部分数据获取失败，请检查网络连接或重试。")

print(f"\n注意事项：")
print("1. DXY使用的是期货合约数据 (DX-Y.NYB)，与现货指数可能略有差异")
print("2. VIX数据仅在美国股市交易日有效，周末和节假日无数据")
print("3. 如果某个指数获取失败，可以尝试手动从其他数据源获取")
print("4. 数据已保存到 ../data/ 目录，与项目主脚本兼容")