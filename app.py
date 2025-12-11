import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import os
import json
from openai import OpenAI

# the newest OpenAI model is "gpt-5" which was released August 7, 2025.
# do not change this unless explicitly requested by the user

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide"
)

st.title("📈Stock Price Predictor")
st.markdown("Predict stock prices using AI-powered analysis")

POPULAR_STOCKS = {
    "Apple": "AAPL",
    "Google": "GOOGL",
    "Microsoft": "MSFT",
    "Amazon": "AMZN",
    "Tesla": "TSLA",
    "Meta": "META",
    "NVIDIA": "NVDA",
    "Netflix": "NFLX",
    "AMD": "AMD",
    "Intel": "INTC"
}

with st.sidebar:
    st.header("Stock Selection")
    
    input_method = st.radio("Choose input method:", ["Popular Stocks", "Custom Symbol"])
    
    if input_method == "Popular Stocks":
        selected_stock = st.selectbox("Select a stock:", list(POPULAR_STOCKS.keys()))
        symbol = POPULAR_STOCKS[selected_stock]
    else:
        symbol = st.text_input("Enter stock symbol:", "AAPL").upper()
    
    st.header("Analysis Settings")
    period = st.selectbox(
        "Historical data period:",
        ["1mo", "3mo", "6mo", "1y", "2y"],
        index=2
    )
    
    analyze_button = st.button("🔍 Analyze & Predict", type="primary", use_container_width=True)


def get_stock_data(symbol, period):
    try:
        stock = yf.Ticker(symbol)
        df = stock.history(period=period)
        if df.empty:
            return None, None
        info = stock.info
        return df, info
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None, None


def calculate_technical_indicators(df):
    df = df.copy()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    df['BB_Middle'] = df['Close'].rolling(window=20).mean()
    bb_std = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
    df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
    
    return df


def create_price_chart(df, symbol):
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=(f'{symbol} Price with Indicators', 'MACD', 'RSI')
    )
    
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price'
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=df.index, y=df['SMA_20'], name='SMA 20', line=dict(color='orange', width=1)),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df['SMA_50'], name='SMA 50', line=dict(color='blue', width=1)),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=df.index, y=df['BB_Upper'], name='BB Upper', line=dict(color='gray', dash='dash', width=1)),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df['BB_Lower'], name='BB Lower', line=dict(color='gray', dash='dash', width=1), fill='tonexty'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=df.index, y=df['MACD'], name='MACD', line=dict(color='blue', width=1)),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=df['Signal_Line'], name='Signal', line=dict(color='orange', width=1)),
        row=2, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=df.index, y=df['RSI'], name='RSI', line=dict(color='purple', width=1)),
        row=3, col=1
    )
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
    
    fig.update_layout(
        height=700,
        xaxis_rangeslider_visible=False,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig


def get_ai_prediction(df, symbol, info):
    if not OPENAI_API_KEY:
        return None, "OpenAI API key not configured"
    
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        recent_data = df.tail(30)
        
        current_price = df['Close'].iloc[-1]
        price_change_1w = ((df['Close'].iloc[-1] / df['Close'].iloc[-5] - 1) * 100) if len(df) >= 5 else 0
        price_change_1m = ((df['Close'].iloc[-1] / df['Close'].iloc[-20] - 1) * 100) if len(df) >= 20 else 0
        avg_volume = df['Volume'].mean()
        volatility = df['Close'].pct_change().std() * 100
        
        current_rsi = df['RSI'].iloc[-1] if 'RSI' in df.columns else None
        current_macd = df['MACD'].iloc[-1] if 'MACD' in df.columns else None
        current_signal = df['Signal_Line'].iloc[-1] if 'Signal_Line' in df.columns else None
        sma_20 = df['SMA_20'].iloc[-1] if 'SMA_20' in df.columns else None
        sma_50 = df['SMA_50'].iloc[-1] if 'SMA_50' in df.columns else None
        
        company_name = info.get('longName', symbol) if info else symbol
        sector = info.get('sector', 'Unknown') if info else 'Unknown'
        industry = info.get('industry', 'Unknown') if info else 'Unknown'
        
        analysis_data = {
            "symbol": symbol,
            "company_name": company_name,
            "sector": sector,
            "industry": industry,
            "current_price": round(current_price, 2),
            "price_change_1_week_percent": round(price_change_1w, 2),
            "price_change_1_month_percent": round(price_change_1m, 2),
            "average_volume": int(avg_volume),
            "volatility_percent": round(volatility, 2),
            "rsi": round(current_rsi, 2) if current_rsi else None,
            "macd": round(current_macd, 4) if current_macd else None,
            "macd_signal": round(current_signal, 4) if current_signal else None,
            "sma_20": round(sma_20, 2) if sma_20 else None,
            "sma_50": round(sma_50, 2) if sma_50 else None,
            "52_week_high": round(df['High'].max(), 2),
            "52_week_low": round(df['Low'].min(), 2)
        }
        
        prompt = f"""You are a stock market analyst. Based on the following technical data for {symbol} ({company_name}), provide price predictions.

Stock Data:
{json.dumps(analysis_data, indent=2)}

Analyze this data and provide:
1. Price predictions for 1 day, 7 days, and 30 days
2. Confidence level for each prediction (low, medium, high)
3. Brief reasoning for your predictions
4. Overall sentiment (bullish, bearish, or neutral)

Respond with JSON in exactly this format:
{{
    "predictions": {{
        "1_day": {{"price": number, "confidence": "low/medium/high"}},
        "7_day": {{"price": number, "confidence": "low/medium/high"}},
        "30_day": {{"price": number, "confidence": "low/medium/high"}}
    }},
    "sentiment": "bullish/bearish/neutral",
    "reasoning": "brief explanation",
    "key_factors": ["factor1", "factor2", "factor3"]
}}"""

        response = client.chat.completions.create(
            model="gpt-5",
            messages=[
                {"role": "system", "content": "You are an expert stock market analyst. Provide realistic predictions based on technical analysis. Always respond with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            max_completion_tokens=1024
        )
        
        result = json.loads(response.choices[0].message.content)
        return result, None
        
    except Exception as e:
        return None, str(e)


def display_predictions(predictions, current_price):
    st.subheader("🤖 AI Price Predictions")
    
    cols = st.columns(3)
    
    timeframes = [("1_day", "1 Day"), ("7_day", "7 Days"), ("30_day", "30 Days")]
    
    for i, (key, label) in enumerate(timeframes):
        with cols[i]:
            pred = predictions["predictions"].get(key, {})
            predicted_price = pred.get("price", current_price)
            confidence = pred.get("confidence", "medium")
            
            change = ((predicted_price / current_price) - 1) * 100
            color = "green" if change >= 0 else "red"
            arrow = "↑" if change >= 0 else "↓"
            
            confidence_colors = {"high": "🟢", "medium": "🟡", "low": "🔴"}
            conf_emoji = confidence_colors.get(confidence, "🟡")
            
            st.metric(
                label=f"{label} Prediction",
                value=f"${predicted_price:.2f}",
                delta=f"{change:+.2f}%"
            )
            st.caption(f"Confidence: {conf_emoji} {confidence.capitalize()}")
    
    sentiment = predictions.get("sentiment", "neutral")
    sentiment_colors = {"bullish": "🟢", "bearish": "🔴", "neutral": "🟡"}
    sentiment_emoji = sentiment_colors.get(sentiment, "🟡")
    
    st.markdown(f"**Overall Sentiment:** {sentiment_emoji} {sentiment.capitalize()}")
    
    st.markdown("**Analysis:**")
    st.info(predictions.get("reasoning", "No analysis available"))
    
    key_factors = predictions.get("key_factors", [])
    if key_factors:
        st.markdown("**Key Factors:**")
        for factor in key_factors:
            st.markdown(f"• {factor}")


def create_prediction_chart(df, predictions, symbol):
    if not predictions:
        return None
    
    current_price = df['Close'].iloc[-1]
    last_date = df.index[-1]
    
    future_dates = [
        last_date + timedelta(days=1),
        last_date + timedelta(days=7),
        last_date + timedelta(days=30)
    ]
    
    pred_prices = [
        predictions["predictions"].get("1_day", {}).get("price", current_price),
        predictions["predictions"].get("7_day", {}).get("price", current_price),
        predictions["predictions"].get("30_day", {}).get("price", current_price)
    ]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df.index[-60:],
        y=df['Close'].tail(60),
        mode='lines',
        name='Historical Price',
        line=dict(color='#1f77b4', width=2)
    ))
    
    all_dates = [last_date] + future_dates
    all_prices = [current_price] + pred_prices
    
    fig.add_trace(go.Scatter(
        x=all_dates,
        y=all_prices,
        mode='lines+markers',
        name='Predicted Price',
        line=dict(color='#ff7f0e', width=2, dash='dash'),
        marker=dict(size=10)
    ))
    
    fig.update_layout(
        title=f'{symbol} Historical vs Predicted Prices',
        xaxis_title='Date',
        yaxis_title='Price ($)',
        height=400,
        showlegend=True
    )
    
    return fig


if analyze_button:
    with st.spinner(f"Fetching data for {symbol}..."):
        df, info = get_stock_data(symbol, period)
    
    if df is not None and not df.empty:
        df = calculate_technical_indicators(df)
        
        col1, col2, col3, col4 = st.columns(4)
        current_price = df['Close'].iloc[-1]
        prev_close = df['Close'].iloc[-2] if len(df) > 1 else current_price
        price_change = current_price - prev_close
        pct_change = (price_change / prev_close) * 100
        
        with col1:
            st.metric("Current Price", f"${current_price:.2f}", f"{price_change:+.2f} ({pct_change:+.2f}%)")
        with col2:
            st.metric("52-Week High", f"${df['High'].max():.2f}")
        with col3:
            st.metric("52-Week Low", f"${df['Low'].min():.2f}")
        with col4:
            st.metric("Avg Volume", f"{df['Volume'].mean():,.0f}")
        
        st.plotly_chart(create_price_chart(df, symbol), use_container_width=True)
        
        if OPENAI_API_KEY:
            with st.spinner("Generating AI predictions..."):
                predictions, error = get_ai_prediction(df, symbol, info)
            
            if predictions:
                display_predictions(predictions, current_price)
                
                prediction_chart = create_prediction_chart(df, predictions, symbol)
                if prediction_chart:
                    st.plotly_chart(prediction_chart, use_container_width=True)
            elif error:
                st.error(f"Could not generate predictions: {error}")
        else:
            st.warning("⚠️ OpenAI API key not configured. Add your API key to enable AI predictions.")
            st.info("To enable AI predictions, add your OPENAI_API_KEY in the Secrets tab.")
        
        with st.expander("📊 View Raw Data"):
            st.dataframe(df.tail(30), use_container_width=True)
    else:
        st.error(f"Could not find stock data for symbol: {symbol}")
        st.info("Please check the symbol and try again. Make sure to use valid stock ticker symbols (e.g., AAPL, GOOGL, MSFT)")
else:
    st.info("👈 Select a stock and click 'Analyze & Predict' to get started!")
    
    st.markdown("### Popular Stocks")
    cols = st.columns(5)
    for i, (name, sym) in enumerate(list(POPULAR_STOCKS.items())[:5]):
        with cols[i]:
            st.markdown(f"**{name}**")
            st.caption(sym)

st.markdown("---")
st.caption("⚠️ Disclaimer: Stock predictions are for educational purposes only. Past performance does not guarantee future results. Always do your own research before making investment decisions.")
