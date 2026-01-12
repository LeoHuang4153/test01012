import pandas as pd
import numpy as np
import warnings
from WindPy import w
from scipy import stats
import os
from common_tools import calculate_turnover, scale_and_average_signals, run_strategy, save_results_to_excel, run_scenarios_analysis

# ========== 参数设置 ==========
start_date = "2002-01-01"
end_date = "2025-12-31"
lookback_windows = [1, 2, 4, 8, 16, 32, 64, 128, 256]  # 回看窗口
normalization_window = 600  # 标准化窗口
signal_lag = 2
vol_scale_cutoff = "2022-12-31"  # 用于计算缩放波动率的截止日期

scenarios = {
    '多空': 'longshort',
    '仅做多': 'long_only',
    '仅做空': 'short_only'
}

# ========== 数据获取 ==========
def fetch_data():
    """获取数据（只获取债券1）"""
    print("正在获取数据...")
    
    # 债券数据
    bond_df = w.wsd("CBA00651.CS", "close", start_date, end_date, "")
    bond_data = pd.DataFrame(bond_df.Data).T
    bond_data.columns = ["bond_close"]
    bond_data.index = pd.to_datetime(bond_df.Times)
    
    # IRS_FR007数据
    irs_df = w.edb("M1004036", start_date, end_date, "Fill=Previous")
    irs_data = pd.DataFrame(irs_df.Data).T
    irs_data.columns = ["irs_rate"]
    irs_data.index = pd.to_datetime(irs_df.Times)
    irs_data = irs_data.resample('D').last().ffill()
    
    # 现金利率数据
    cash_df = w.edb("M1001795", start_date, end_date, "Fill=Previous")
    cash_data = pd.DataFrame(cash_df.Data).T
    cash_data.columns = ["cash_rate"]
    cash_data.index = pd.to_datetime(cash_df.Times)
    cash_data = cash_data.resample('D').last().ffill()
    
    # 合并数据
    df = pd.concat([bond_data, irs_data, cash_data], axis=1)
    all_dates = pd.date_range(start=df.index.min(), end=df.index.max(), freq='D')
    df = df.reindex(all_dates).ffill()
    
    # 计算收益率
    df["bond_return"] = np.log(df["bond_close"] / df["bond_close"].shift(1))
    df["cash_return"] = np.log(1 + df["cash_rate"] / 100 / 365)
    
    print(f"数据获取完成，时间范围: {df.index.min()} 到 {df.index.max()}")
    print(f"总数据点数: {len(df)}")
    
    return df.dropna()

# ========== 计算各窗口信号 ==========
def calculate_window_signals(df, lookback_windows, normalization_window):
    """
    计算每个回看窗口的信号
    直接使用正态分布CDF将标准化后的IRS变动转换为信号
    """
    print("\n正在计算各窗口信号...")
    
    # 计算IRS利率波动率
    df["vol_32"] = df["irs_rate"].rolling(32).std()
    
    # 存储每个窗口的信号
    all_signals = pd.DataFrame(index=df.index)
    
    for window in lookback_windows:
        print(f"  计算窗口 {window} 天...")
        
        # 计算IRS利率变动
        irs_change = df["irs_rate"] - df["irs_rate"].shift(window)
        
        # 计算经波动率调整的IRS利率变动
        irs_change_adj = irs_change / df["vol_32"]
        
        # 使用滚动窗口标准化
        roll_mean = irs_change_adj.rolling(normalization_window).mean()
        roll_std = irs_change_adj.rolling(normalization_window).std()
        
        # 标准化为Z分数
        z_score = (irs_change_adj - roll_mean) / (roll_std + 1e-8)
        
        # 直接使用正态分布CDF转换为信号
        # CDF值在0-1之间，减去0.5后乘以2，使信号在-1到1之间
        signal = (2 * stats.norm.cdf(z_score) - 1) * (-1)
        
        # 存储信号
        all_signals[f'window_{window}'] = signal
    
    # 删除NaN值
    all_signals = all_signals.dropna()
    df = df.loc[all_signals.index]
    
    print(f"信号计算完成，有效信号点数: {len(all_signals)}")
    
    return df, all_signals

# ========== 运行回测 ==========
def main():
    # 初始化Wind
    w.start()
    
    try:
        # 获取数据
        df = fetch_data()
        
        # 计算各窗口信号
        df_with_signals, window_signals = calculate_window_signals(df, lookback_windows, normalization_window)
        
        # 缩放并平均信号 (使用common_tools)
        combined_signal, scaled_signals, scale_factors = scale_and_average_signals(
            window_signals, vol_scale_cutoff
        )
        
        # 运行不同情景的策略 (使用common_tools)
        title = "直接CDF转换策略绩效分析"
        results, nav_curves, signals_processed, turnover_details = run_scenarios_analysis(
            df_with_signals, combined_signal, window_signals, scenarios, 
            lookback_windows, signal_lag, freq='D', title=title
        )
        
        # 准备参数字典
        params_dict = {
            '开始日期': start_date,
            '结束日期': end_date,
            '回看窗口': str(lookback_windows),
            '标准化窗口': str(normalization_window),
            '信号滞后': str(signal_lag),
            '波动率缩放截止日期': vol_scale_cutoff,
            '信号转换方法': '直接CDF转换'
        }

        # 保存结果到Excel (使用common_tools)
        excel_file = save_results_to_excel(
            results, scale_factors, combined_signal, scaled_signals, 
            nav_curves, signals_processed, df_with_signals, turnover_details,
            params_dict, output_prefix="IRS_CDF策略"
        )
        
        print(f"\n{'='*80}")
        print("所有分析完成！")
        print(f"结果已保存至: {excel_file}")
        print(f"{'='*80}")
        
        return results, combined_signal, scale_factors, excel_file
        
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        traceback.print_exc()
    finally:
        w.stop()

# ========== 执行主程序 ==========
if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    main()
