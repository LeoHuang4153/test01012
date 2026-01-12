import pandas as pd
import numpy as np
import os
from datetime import datetime

# ========== 计算换手率 ==========
def calculate_turnover(signal_series, signal_lag=0, freq='M'):
    """
    计算换手率
    换手率 = 年化平均每期仓位变化绝对值
    
    参数:
    signal_series: 信号序列
    signal_lag: 信号滞后
    freq: 频率 ('M' for Monthly, 'D' for Daily)
    """
    # 确定年化因子
    if freq == 'M':
        annual_factor = 12
    elif freq == 'D':
        annual_factor = 252
    else:
        raise ValueError(f"不支持的频率: {freq}, 请使用 'M' 或 'D'")

    # 应用信号滞后
    if signal_lag > 0:
        signal_series = signal_series.shift(signal_lag)
    
    # 计算每期仓位变化（绝对值）
    period_turnover = np.abs(signal_series.diff())
    
    # 去除NaN值
    period_turnover = period_turnover.dropna()
    
    # 计算平均每期换手率
    avg_period_turnover = period_turnover.mean()
    
    # 年化换手率
    annual_turnover = avg_period_turnover * annual_factor
    
    return annual_turnover

# ========== 缩放并平均信号 ==========
def scale_and_average_signals(signals_df, cutoff_date):
    """
    将每个窗口的信号除以cutoff_date以前的波动率进行缩放，然后平均
    """
    print(f"\n正在缩放信号（使用{cutoff_date}前的波动率）...")
    
    # 计算每个窗口信号在cutoff_date前的波动率
    scale_factors = {}
    scaled_signals = pd.DataFrame(index=signals_df.index)
    
    # 截断日期前的数据
    pre_cutoff_mask = signals_df.index <= pd.Timestamp(cutoff_date)
    
    for col in signals_df.columns:
        # 计算cutoff_date前的信号波动率
        pre_cutoff_signal = signals_df.loc[pre_cutoff_mask, col]
        window_vol = pre_cutoff_signal.std()
        
        # 避免除以0
        if window_vol == 0:
            window_vol = 1e-8
            
        scale_factors[col] = window_vol
        
        # 缩放整个时间序列的信号
        scaled_signals[col] = signals_df[col] / window_vol
    
    # 计算平均信号
    combined_signal = scaled_signals.mean(axis=1)
    combined_signal.name = 'combined_signal'
    
    print("缩放因子计算完成")
    
    return combined_signal, scaled_signals, scale_factors

# ========== 策略回测函数 ==========
def run_strategy(df, combined_signal, scenario_type, signal_lag=1, freq='M'):
    """
    使用组合信号运行策略，返回绩效指标和净值曲线
    
    参数:
    df: 包含 'bond_return' 和 'cash_return' 列的数据框
    combined_signal: 组合信号
    scenario_type: 情景类型 ('long_only', 'short_only', 'longshort')
    signal_lag: 信号滞后
    freq: 频率 ('M' for Monthly, 'D' for Daily)
    """
    # 确定年化因子
    if freq == 'M':
        annual_factor = 12
    elif freq == 'D':
        annual_factor = 252
    else:
        raise ValueError(f"不支持的频率: {freq}, 请使用 'M' 或 'D'")

    # 复制数据
    df_copy = df.copy()
    
    # 确保combined_signal与df索引对齐
    combined_signal_aligned = combined_signal.reindex(df_copy.index)
    
    # 应用信号滞后
    signal = combined_signal_aligned.shift(signal_lag)
    
    # 根据策略情景处理信号
    if scenario_type == 'long_only':
        signal_processed = np.maximum(signal, 0)
    elif scenario_type == 'short_only':
        signal_processed = np.minimum(signal, 0)
    else:  # longshort
        signal_processed = signal
    
    # 删除NaN值
    valid_mask = signal_processed.notna()
    signal_processed = signal_processed[valid_mask]
    df_copy = df_copy.loc[signal_processed.index]
    
    # 计算换手率 (lag=0 because signal is already processed/shifted)
    turnover = calculate_turnover(signal_processed, signal_lag=0, freq=freq)
    
    # 计算超额收益
    if "bond_return" not in df_copy.columns or "cash_return" not in df_copy.columns:
         raise ValueError("DataFrame必须包含 'bond_return' 和 'cash_return' 列")

    excess_return = df_copy["bond_return"] - df_copy["cash_return"]
    strategy_excess = signal_processed * excess_return
    
    # 绩效指标计算
    period_return = strategy_excess
    
    # 计算年度化绩效指标
    ann_return = period_return.mean() * annual_factor * 100
    ann_std = period_return.std() * np.sqrt(annual_factor) * 100
    
    # 计算信息比率
    ir = ann_return / ann_std if ann_std != 0 else 0
    
    # 计算累计净值
    cum_return = (1 + period_return).cumprod()
    max_drawdown = (cum_return / cum_return.expanding().max() - 1).min() * 100
    
    # 计算胜率
    win_rate = (period_return > 0).mean() * 100
    
    # 计算Calmar比率
    calmar = abs(ann_return / max_drawdown) if max_drawdown != 0 else 0
    
    # 计算夏普比率（相对于无风险利率，此处假设period_return为超额收益，即针对无风险基准）
    # 注意：原代码中 Sharpe = mean/std * sqrt(freq)
    sharpe = (period_return.mean() / period_return.std()) * np.sqrt(annual_factor) if period_return.std() != 0 else 0
    
    # 计算最大回撤持续时间
    drawdown = (cum_return / cum_return.expanding().max() - 1) * 100
    drawdown_duration = (drawdown < 0).astype(int)
    max_dd_duration = drawdown_duration.max()
    
    # 计算索提诺比率
    downside_returns = period_return[period_return < 0]
    downside_std = downside_returns.std() * np.sqrt(annual_factor) * 100 if len(downside_returns) > 0 else 0
    sortino = ann_return / downside_std if downside_std != 0 else 0
    
    result = {
        'scenario': scenario_type,
        'ir': ir,
        'sharpe': sharpe,
        'sortino': sortino,
        'ann_return': ann_return,
        'ann_std': ann_std,
        'max_drawdown': max_drawdown,
        'max_dd_duration': max_dd_duration,
        'win_rate': win_rate,
        'calmar': calmar,
        'annual_turnover': turnover * 100,  # 转换为百分比
        'final_net_value': cum_return.iloc[-1],
        'total_periods': len(period_return),
        'total_years': len(period_return) / annual_factor,
        'start_date': df_copy.index[0].strftime('%Y-%m-%d'),
        'end_date': df_copy.index[-1].strftime('%Y-%m-%d')
    }
    
    # 为了兼容性，添加特定频率的键
    if freq == 'M':
        result['total_months'] = len(period_return)
    else:
        result['total_days'] = len(period_return)
        
    return result, cum_return, signal_processed

# ========== 运行场景分析 ==========
def run_scenarios_analysis(df, combined_signal, window_signals, scenarios, lookback_windows, signal_lag, freq, title="策略绩效分析"):
    """
    运行多个情景的策略分析，计算换手率并打印摘要
    
    参数:
    df: 包含市场数据的DataFrame
    combined_signal: 组合信号
    window_signals: 各窗口信号
    scenarios: 情景字典 {'name': 'type'}
    lookback_windows: 回看窗口列表
    signal_lag: 信号滞后
    freq: 频率 ('M' for Monthly, 'D' for Daily)
    title: 分析标题
    
    返回:
    results, nav_curves, signals_processed, turnover_details
    """
    print(f"\n{'='*80}")
    print(title)
    print(f"{'='*80}")
    
    results = []
    nav_curves = {}
    signals_processed = {}
    turnover_details = []
    
    # 确定窗口单位标签
    window_unit = '个月' if freq == 'M' else '天'

    for scenario_name, scenario_type in scenarios.items():
        print(f"运行 {scenario_name} 策略...")
        result, nav_curve, signal_processed = run_strategy(
            df, combined_signal, scenario_type, signal_lag, freq=freq
        )
        result['scenario_name'] = scenario_name
        results.append(result)
        nav_curves[scenario_name] = nav_curve
        signals_processed[scenario_name] = signal_processed
        
        # 计算各窗口换手率
        window_turnovers = {}
        for window in lookback_windows:
            window_signal = window_signals[f'window_{window}']
            window_turnover = calculate_turnover(window_signal, signal_lag, freq=freq)
            window_turnovers[f'窗口{window}{window_unit}'] = window_turnover * 100
        
        # 计算组合信号换手率
        combined_turnover = calculate_turnover(combined_signal, signal_lag, freq=freq)
        
        turnover_details.append({
            '策略': scenario_name,
            '组合信号换手率(%)': combined_turnover * 100,
            **window_turnovers
        })
        
        # 打印简要结果
        print(f"  信息比率(IR): {result['ir']:.3f}")
        print(f"  夏普比率: {result['sharpe']:.3f}")
        print(f"  年化收益: {result['ann_return']:.2f}%")
        print(f"  年化波动: {result['ann_std']:.2f}%")
        print(f"  最大回撤: {result['max_drawdown']:.2f}%")
        print(f"  年化换手率: {result['annual_turnover']:.2f}%")
        print("-" * 40)
        
    return results, nav_curves, signals_processed, turnover_details

# ========== 保存结果到Excel ==========
def save_results_to_excel(results, scale_factors, combined_signal, scaled_signals, 
                         nav_curves, signals_processed, df, turnover_details, 
                         params_dict, output_prefix="策略"):
    """
    将所有结果保存到单个Excel文件
    
    参数:
    results: 绩效结果列表
    scale_factors: 缩放因子字典
    combined_signal: 组合信号Series
    scaled_signals: 各窗口缩放信号DataFrame
    nav_curves: 净值曲线字典
    signals_processed: 处理后信号字典
    df: 原始数据
    turnover_details: 换手率详情列表
    params_dict: 策略参数字典 (用于生成参数表)
    output_prefix: 输出文件名前缀
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    excel_filename = f"output/{output_prefix}_结果_{timestamp}.xlsx"
    
    # 确保输出目录存在
    os.makedirs('output', exist_ok=True)
    
    print(f"\n正在保存结果到Excel文件: {excel_filename}")
    
    # 创建Excel写入器
    with pd.ExcelWriter(excel_filename, engine='openpyxl') as writer:
        # 1. 绩效汇总表（详细版）
        perf_df = pd.DataFrame(results)
        
        # 构建列列表，动态调整 total_months/total_days
        cols = ['scenario_name', 'ir', 'sharpe', 'sortino', 'ann_return', 'ann_std', 
                'max_drawdown', 'max_dd_duration', 'win_rate', 'calmar', 
                'annual_turnover', 'final_net_value', 'total_years', 
                'start_date', 'end_date']
        
        if 'total_months' in perf_df.columns:
             cols.insert(12, 'total_months')
        elif 'total_days' in perf_df.columns:
             cols.insert(12, 'total_days')
        else:
             cols.insert(12, 'total_periods')
             
        # 过滤掉不存在的列以防万一
        cols = [c for c in cols if c in perf_df.columns]
        
        perf_df = perf_df[cols]
        perf_df.to_excel(writer, sheet_name='绩效汇总', index=False)
        
        # 2. 缩放因子表
        scale_df = pd.DataFrame.from_dict(scale_factors, orient='index', columns=['缩放因子'])
        scale_df.index.name = '窗口'
        scale_df.reset_index(inplace=True)
        scale_df.to_excel(writer, sheet_name='缩放因子', index=False)
        
        # 3. 组合信号表
        combined_signal_df = pd.DataFrame({
            '日期': combined_signal.index,
            '组合信号': combined_signal.values
        })
        combined_signal_df.to_excel(writer, sheet_name='组合信号', index=False)
        
        # 4. 各窗口缩放信号表
        scaled_signals_df = scaled_signals.copy()
        scaled_signals_df.reset_index(inplace=True)
        scaled_signals_df.rename(columns={'index': '日期'}, inplace=True)
        scaled_signals_df.to_excel(writer, sheet_name='各窗口缩放信号', index=False)
        
        # 5. 原始数据表
        data_df = df.copy()
        data_df.reset_index(inplace=True)
        data_df.rename(columns={'index': '日期'}, inplace=True)
        data_df.to_excel(writer, sheet_name='原始数据', index=False)
        
        # 6-8. 各策略净值曲线
        for scenario_name, nav_data in nav_curves.items():
            nav_df = pd.DataFrame({
                '日期': nav_data.index,
                '净值': nav_data.values
            })
            sheet_name = f"{scenario_name}净值曲线"
            if len(sheet_name) > 31:
                sheet_name = sheet_name[:31]
            nav_df.to_excel(writer, sheet_name=sheet_name, index=False)
        
        # 9-11. 各策略信号序列
        for scenario_name, signal_data in signals_processed.items():
            signal_df = pd.DataFrame({
                '日期': signal_data.index,
                '信号': signal_data.values
            })
            sheet_name = f"{scenario_name}信号"
            if len(sheet_name) > 31:
                sheet_name = sheet_name[:31]
            signal_df.to_excel(writer, sheet_name=sheet_name, index=False)
        
        # 12. 策略参数表
        if params_dict:
            params_df = pd.DataFrame({
                '参数': list(params_dict.keys()),
                '值': list(params_dict.values())
            })
            params_df.to_excel(writer, sheet_name='策略参数', index=False)
        
        # 13. 换手率详细分析
        turnover_df = pd.DataFrame(turnover_details)
        turnover_df.to_excel(writer, sheet_name='换手率分析', index=False)
    
    print(f"结果已保存至: {excel_filename}")
    return excel_filename
