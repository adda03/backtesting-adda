import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse

def load_data(filepath):
    """
    Loads data from a CSV file into a pandas DataFrame.

    Args:
        filepath (str): The path to the CSV file.

    Returns:
        pd.DataFrame: The loaded data.
    """
    try:
        df = pd.read_csv(filepath)
        # Keep original index for reporting errors
        original_indices = df.index
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        # Report rows with parsing errors
        invalid_mask = df['Date'].isna()
        if invalid_mask.any():
            invalid_rows = original_indices[invalid_mask].tolist()
            print(f"Warning: Could not parse dates for rows with original indices: {invalid_rows}")

        df = df.dropna(subset=['Date'])
        df = df.set_index('Date')
        print(f"Data loaded successfully from {filepath}")
        return df
    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        return None

def correct_outliers(df, window=20, std_dev_multiplier=3):
    """
    Detects and corrects outliers in the financial data.

    Args:
        df (pd.DataFrame): The input data with Open, High, Low, Close columns.
        window (int): The rolling window size for calculating the moving average of the daily range.
        std_dev_multiplier (int): The number of standard deviations to define an outlier.

    Returns:
        pd.DataFrame: The data with outliers corrected.
    """
    # Calculate daily range
    df['Daily_Range'] = df['High'] - df['Low']

    # Calculate the rolling mean of the daily range
    df['Rolling_Mean_Range'] = df['Daily_Range'].rolling(window=window).mean()

    # Identify outliers
    df['Is_Outlier'] = df['Daily_Range'] > (df['Rolling_Mean_Range'] * std_dev_multiplier)

    corrected_data_info = []

    # To store the corrected data
    df_corrected = df.copy()

    outlier_indices = df[df['Is_Outlier']].index
    outlier_set = set(outlier_indices)

    for i, idx in enumerate(outlier_indices):
        # Check for consecutive outliers
        prev_day_loc = df.index.get_loc(idx) - 1
        if prev_day_loc >= 0:
            prev_day = df.index[prev_day_loc]
            if prev_day in outlier_set:
                print(f"Ignoring consecutive outlier at index {idx.date()}")
                continue

        # Get 5 samples before and 5 after
        start_loc = df.index.get_loc(idx)

        before_indices = df.iloc[max(0, start_loc - 5):start_loc].index
        after_indices = df.iloc[start_loc + 1:start_loc + 6].index

        local_indices = before_indices.union(after_indices)

        # Exclude other outliers from the local average calculation
        local_indices_no_outliers = [d for d in local_indices if d not in outlier_set]

        if len(local_indices_no_outliers) > 0:
            local_avg = df.loc[local_indices_no_outliers, ['Open', 'High', 'Low', 'Close']].mean()

            original_values = df.loc[idx, ['Open', 'High', 'Low', 'Close']].to_dict()

            df_corrected.loc[idx, 'Open'] = local_avg['Open']
            df_corrected.loc[idx, 'High'] = local_avg['High']
            df_corrected.loc[idx, 'Low'] = local_avg['Low']
            df_corrected.loc[idx, 'Close'] = local_avg['Close']

            corrected_data_info.append({
                'Index': idx.date(),
                'Original': original_values,
                'Corrected': local_avg.to_dict()
            })
            print(f"Corrected outlier at index {idx.date()}")

    if corrected_data_info:
        print("\nCorrected Data Report:")
        for info in corrected_data_info:
            print(f"Index: {info['Index']}")
            print(f"  Original: {info['Original']}")
            print(f"  Corrected: {info['Corrected']}")

    # Drop helper columns
    df_corrected = df_corrected.drop(columns=['Daily_Range', 'Rolling_Mean_Range', 'Is_Outlier'])

    return df_corrected


def resample_to_weekly(df, weekdays=[0, 1, 2, 3, 4]):
    """
    Resamples daily data to weekly data.

    Args:
        df (pd.DataFrame): The daily data.
        weekdays (list): A list of integers representing the weekdays to include (0=Monday, 6=Sunday).

    Returns:
        pd.DataFrame: The weekly data.
    """
    # Filter for selected weekdays
    df_filtered = df[df.index.dayofweek.isin(weekdays)]

    # Define aggregation rules
    agg_rules = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum'
    }

    # Resample to weekly data, using Monday as the start of the week
    weekly_df = df_filtered.resample('W-MON').agg(agg_rules)

    # Drop rows with no data for the week
    weekly_df.dropna(inplace=True)

    return weekly_df


def calculate_smas(df):
    """
    Calculates 10-week and 30-week SMAs.

    Args:
        df (pd.DataFrame): The weekly data.

    Returns:
        pd.DataFrame: The weekly data with SMA columns.
    """
    df['SMA10'] = df['Close'].rolling(window=10).mean()
    df['SMA30'] = df['Close'].rolling(window=30).mean()
    return df


def run_strategy(df, starting_capital=1000000):
    """
    Executes the trading strategy and returns the list of trades.

    Args:
        df (pd.DataFrame): The weekly data with SMAs.
        starting_capital (float): The initial capital for trading.

    Returns:
        (list, pd.DataFrame): A tuple containing the list of trades and the dataframe with signals.
    """
    # Create signals
    df['SMA10_prev'] = df['SMA10'].shift(1)
    df['SMA30_prev'] = df['SMA30'].shift(1)

    df['Signal'] = 0
    # Buy signal: 10WSMA crosses above 30WSMA
    df.loc[(df['SMA10_prev'] < df['SMA30_prev']) & (df['SMA10'] > df['SMA30']), 'Signal'] = 1

    trades = []
    in_trade = False
    current_trade = {}

    for i in range(len(df)):
        if not in_trade:
            if df['Signal'].iloc[i] == 1:
                in_trade = True
                current_trade = {
                    'entry_date': df.index[i],
                    'entry_price': df['Close'].iloc[i],
                    'stop_loss': df['Low'].iloc[i]
                }
        else:
            exit_condition_met = False
            exit_price = 0
            exit_reason = ""

            # Stop-loss exit
            if df['Low'].iloc[i] <= current_trade['stop_loss']:
                exit_condition_met = True
                exit_price = current_trade['stop_loss']
                exit_reason = "Stop-loss"
            # Primary exit
            elif df['Close'].iloc[i] < df['SMA30'].iloc[i]:
                exit_condition_met = True
                exit_price = df['Close'].iloc[i]
                exit_reason = "Close below SMA30"

            if exit_condition_met:
                in_trade = False
                current_trade['exit_date'] = df.index[i]
                current_trade['exit_price'] = exit_price
                current_trade['exit_reason'] = exit_reason

                # Calculate P&L
                num_shares = starting_capital / current_trade['entry_price']
                current_trade['pnl'] = (current_trade['exit_price'] - current_trade['entry_price']) * num_shares

                trades.append(current_trade)
                current_trade = {}

    df.drop(columns=['SMA10_prev', 'SMA30_prev'], inplace=True)

    # If a trade is still open at the end of the data, close it
    if in_trade:
        current_trade['exit_date'] = df.index[-1]
        current_trade['exit_price'] = df['Close'].iloc[-1]
        current_trade['exit_reason'] = "End of data"

        num_shares = starting_capital / current_trade['entry_price']
        current_trade['pnl'] = (current_trade['exit_price'] - current_trade['entry_price']) * num_shares

        trades.append(current_trade)

    return trades, df


def report_performance(trades):
    """
    Calculates and prints performance metrics based on the list of trades.

    Args:
        trades (list): A list of dictionaries, where each dictionary represents a trade.
    """
    if not trades:
        print("\n--- Performance Report ---")
        print("No trades were executed.")
        print("--------------------------")
        return

    total_trades = len(trades)
    pnls = [trade['pnl'] for trade in trades]

    positive_pnls = [pnl for pnl in pnls if pnl > 0]
    negative_pnls = [pnl for pnl in pnls if pnl < 0]

    max_profit = max(positive_pnls) if positive_pnls else 0
    max_loss = min(negative_pnls) if negative_pnls else 0

    cumulative_profit = sum(pnls)

    print("\n--- Performance Report ---")
    print(f"Total Trades: {total_trades}")
    print(f"Cumulative Profit: {cumulative_profit:,.2f}")
    print(f"Maximum Profit per Trade: {max_profit:,.2f}")
    print(f"Maximum Loss per Trade: {max_loss:,.2f}")
    print("--------------------------")


def plot_results(df, trades):
    """
    Generates and saves a plot of the trading results.

    Args:
        df (pd.DataFrame): The weekly data with signals.
        trades (list): A list of trade dictionaries.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

    # Panel 1: Price, SMAs, and Trade Signals
    ax1.plot(df.index, df['Close'], label='Close Price', color='blue')
    ax1.plot(df.index, df['SMA10'], label='10-Week SMA', color='orange')
    ax1.plot(df.index, df['SMA30'], label='30-Week SMA', color='green')

    # Plotting trade entry and exit points
    if trades:
        entry_dates = [trade['entry_date'] for trade in trades]
        entry_prices = [trade['entry_price'] for trade in trades]
        exit_dates = [trade['exit_date'] for trade in trades]
        exit_prices = [trade['exit_price'] for trade in trades]

        ax1.plot(entry_dates, entry_prices, '^', markersize=10, color='g', label='Trade Entry')
        ax1.plot(exit_dates, exit_prices, 'v', markersize=10, color='r', label='Trade Exit')

    ax1.set_title('Trading Strategy Backtest')
    ax1.set_ylabel('Price')
    ax1.legend()
    ax1.grid(True)

    # Panel 2: Cumulative Profit
    if trades:
        trade_dates = [trade['exit_date'] for trade in trades]
        pnl_values = [trade['pnl'] for trade in trades]
        cumulative_pnl = np.cumsum(pnl_values)

        ax2.plot(trade_dates, cumulative_pnl, label='Cumulative Profit', color='purple', marker='o')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Cumulative Profit')
        ax2.legend()
        ax2.grid(True)

    plt.tight_layout()
    plt.savefig('trade_analysis.png')
    print("\nPlot saved to trade_analysis.png")


def generate_output_csv(df, trades):
    """
    Generates the final output CSV file with all the analysis.

    Args:
        df (pd.DataFrame): The weekly data with signals.
        trades (list): The list of executed trades.
    """
    if trades:
        # Add P&L and Cumulative Profit columns
        df['P&L'] = 0.0
        df['Cumulative_Profit'] = 0.0

        cumulative_profit = 0
        for trade in trades:
            exit_date = trade['exit_date']
            pnl = trade['pnl']
            cumulative_profit += pnl

            if exit_date in df.index:
                df.loc[exit_date, 'P&L'] = pnl
                df.loc[exit_date, 'Cumulative_Profit'] = cumulative_profit

        # Forward fill the cumulative profit
        df['Cumulative_Profit'] = df['Cumulative_Profit'].replace(0, np.nan)
        df['Cumulative_Profit'] = df['Cumulative_Profit'].ffill()
        df['Cumulative_Profit'] = df['Cumulative_Profit'].fillna(0)

    df.to_csv('test_out.csv')
    print("\nFinal output saved to test_out.csv")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Backtest a trading strategy.')
    parser.add_argument('csv_file', type=str, help='The path to the CSV file with historical data.')
    parser.add_argument('--weekdays', type=str, default='0,1,2,3,4', help='Comma-separated list of weekdays to include (0=Mon, 6=Sun).')
    args = parser.parse_args()

    daily_data = load_data(args.csv_file)

    if daily_data is not None:
        # Correct outliers
        corrected_data = correct_outliers(daily_data)

        # Resample to weekly data
        try:
            weekdays = [int(day) for day in args.weekdays.split(',')]
        except ValueError:
            print("Error: --weekdays must be a comma-separated list of integers.")
            exit()

        weekly_data = resample_to_weekly(corrected_data, weekdays)

        # Calculate SMAs
        weekly_data = calculate_smas(weekly_data)
        weekly_data.dropna(inplace=True)

        # Run the trading strategy
        trades, weekly_data_with_signals = run_strategy(weekly_data.copy())

        print("\nTrades:")
        if not trades:
            print("No trades were executed.")
        else:
            for trade in trades:
                print(trade)

        report_performance(trades)

        plot_results(weekly_data_with_signals, trades)

        generate_output_csv(weekly_data_with_signals, trades)
