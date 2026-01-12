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
lookback_windows = [1, 2, 3, 6, 12]  # 回看窗口(月数)
normalization_window = 30  # 标准化窗口(月数)
signal_lag = 1  # 月频信号滞后
vol_scale_cutoff = "2022-12-31"  # 用于计算缩放波动率的截止日期

scenarios = {
    '多空': 'longshort',
    '仅做多': 'long_only',
    '仅做空': 'short_only'
}

# ========== 数据获取 ==========
def fetch_data():
    """获取数据"""
    print("正在获取数据...")
    
    # PPI环比数据
    ppi_df = w.edb("M0017134", start_date, end_date, "Fill=Previous")
    ppi_data = pd.DataFrame(ppi_df.Data).T
    ppi_data.columns = ["ppi_yoy"]
    ppi_data.index = pd.to_datetime(ppi_df.Times)
    
    # 债券数据
    bond_df = w.wsd("CBA00651.CS", "close", start_date, end_date, "")
    bond_data = pd.DataFrame(bond_df.Data).T
    bond_data.columns = ["bond_close"]
    bond_data.index = pd.to_datetime(bond_df.Times)
    
    # 现金利率数据
    cash_df = w.edb("M1001795", start_date, end_date, "Fill=Previous")
    cash_data = pd.DataFrame(cash_df.Data).T
    cash_data.columns = ["cash_rate"]
    cash_data.index = pd.to_datetime(cash_df.Times)
    
    print(f"PPI数据时间范围: {ppi_data.index.min()} 到 {ppi_data.index.max()}")
    print(f"债券数据时间范围: {bond_data.index.min()} 到 {bond_data.index.max()}")
    
    return ppi_data, bond_data, cash_data

def process_monthly_data(ppi_data, bond_data, cash_data):
    """将数据统一处理为月度频率"""
    print("\n正在处理月度数据...")
    
    # 处理PPI数据 - 转换为月度频率
    ppi_monthly = ppi_data.resample('M').last()
    
    # 处理债券数据 - 获取月末价格
    bond_monthly = bond_data.resample('M').last()
    
    # 计算债券月度收益率
    bond_monthly["bond_return"] = np.log(bond_monthly["bond_close"] / bond_monthly["bond_close"].shift(1))
    
    # 处理现金利率 - 获取月末利率
    cash_monthly = cash_data.resample('M').last()
    
    # 计算月度现金收益（假设每月平均利率）
    cash_monthly["cash_return"] = np.log(1 + cash_monthly["cash_rate"] / 100 / 12)
    
    # 合并数据
    df = pd.concat([ppi_monthly, bond_monthly[["bond_close", "bond_return"]], 
                    cash_monthly[["cash_rate", "cash_return"]]], axis=1)
    
    # 创建连续的月度索引
    all_months = pd.date_range(start=df.index.min(), end=df.index.max(), freq='M')
    df = df.reindex(all_months).ffill()
    
    print(f"月度数据处理完成，时间范围: {df.index.min()} 到 {df.index.max()}")
    print(f"总月份数: {len(df)}")
    
    return df.dropna()

# ========== 计算各窗口信号 ==========
def calculate_window_signals(df, lookback_windows, normalization_window):
    """
    计算每个回看窗口的信号
    直接使用正态分布CDF将标准化后的PPI变动转换为信号
    """
    print("\n正在计算各窗口信号...")
    
    # 计算PPI波动率（基于12个月窗口）
    df["vol_32"] = df["ppi_yoy"].rolling(12).std()
    
    # 存储每个窗口的信号
    all_signals = pd.DataFrame(index=df.index)
    
    for window in lookback_windows:
        print(f"  计算窗口 {window} 个月...")
        
        # 计算PPI同比变动
        ppi_change = df["ppi_yoy"] - df["ppi_yoy"].shift(window)
        
        # 计算经波动率调整的PPI变动
        ppi_change_adj = ppi_change / (df["vol_32"] + 1e-8)
        
        # 使用滚动窗口标准化
        roll_mean = ppi_change_adj.rolling(normalization_window).mean()
        roll_std = ppi_change_adj.rolling(normalization_window).std()
        
        # 标准化为Z分数
        z_score = (ppi_change_adj - roll_mean) / (roll_std + 1e-8)
        
        # 直接使用正态分布CDF转换为信号
        # PPI上升通常对债券不利（负信号），下降对债券有利（正信号）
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
        ppi_data, bond_data, cash_data = fetch_data()
        
        # 处理为月度数据
        df_monthly = process_monthly_data(ppi_data, bond_data, cash_data)
        
        # 计算各窗口信号
        df_with_signals, window_signals = calculate_window_signals(
            df_monthly, lookback_windows, normalization_window
        )
        
        # 缩放并平均信号 (使用common_tools)
        combined_signal, scaled_signals, scale_factors = scale_and_average_signals(
            window_signals, vol_scale_cutoff
        )
        
        # 运行不同情景的策略 (使用common_tools)
        title = "PPI同比CDF转换策略绩效分析（月度频率）"
        results, nav_curves, signals_processed, turnover_details = run_scenarios_analysis(
            df_with_signals, combined_signal, window_signals, scenarios, 
            lookback_windows, signal_lag, freq='M', title=title
        )
        
        # 准备参数字典
        params_dict = {
            '开始日期': start_date,
            '结束日期': end_date,
            '回看窗口(月)': str(lookback_windows),
            '标准化窗口(月)': str(normalization_window),
            '信号滞后(月)': str(signal_lag),
            '波动率缩放截止日期': vol_scale_cutoff,
            '信号转换方法': '直接CDF转换',
            '数据频率': '月度'
        }

        # 保存结果到Excel (使用common_tools)
        excel_file = save_results_to_excel(
            results, scale_factors, combined_signal, scaled_signals, 
            nav_curves, signals_processed, df_with_signals, turnover_details,
            params_dict, output_prefix="PPI_CDF策略"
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
