import streamlit as st
import preprocessor, helper
import matplotlib.pyplot as plt
import seaborn as sns
import calendar

st.set_page_config(page_title="WhatsApp Analyzer", layout="wide")

st.sidebar.title("📊 WhatsApp Chat Analyzer")
uploaded_file = st.sidebar.file_uploader("📁 Choose a file")

if uploaded_file is not None:

    with st.spinner("Analyzing chat..."):
        data = uploaded_file.read().decode("utf-8")
        df = preprocessor.preprocess(data)

    # ================== USER ==================
    user_list = df['user'].unique().tolist()
    if 'group_notification' in user_list:
        user_list.remove('group_notification')

    user_list.sort()
    user_list.insert(0, "Overall")

    selected_user = st.sidebar.selectbox("👤 Show analysis", user_list)

    st.title("📊 Chat Analysis Dashboard")

    # ================== STATS ==================
    num_messages, words, num_media_messages, num_links = helper.fetch_stats(selected_user, df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("💬 Messages", num_messages)
    col2.metric("📝 Words", words)
    col3.metric("📷 Media", num_media_messages)
    col4.metric("🔗 Links", num_links)

    st.markdown("---")

    # ================== TIMELINE ==================
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📅 Monthly Timeline")
        timeline = helper.monthly_timeline(selected_user, df)
        fig, ax = plt.subplots()
        ax.plot(timeline['time'], timeline['message'])
        plt.xticks(rotation=45)
        st.pyplot(fig)

    with col2:
        st.subheader("📈 Daily Timeline")
        daily = helper.daily_timeline(selected_user, df)
        daily['rolling'] = daily['message'].rolling(7).mean()

        fig, ax = plt.subplots()
        ax.plot(daily['only_date'], daily['message'], alpha=0.3, label="Daily")
        ax.plot(daily['only_date'], daily['rolling'], label="7-day avg")
        ax.legend()
        plt.xticks(rotation=45)
        st.pyplot(fig)

    st.markdown("---")

    # ================== ACTIVITY ==================
    st.subheader("🔥 Activity Analysis")

    col1, col2 = st.columns(2)

    with col1:
        days_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
        busy_day = helper.week_activity_map(selected_user, df).reindex(days_order)

        fig, ax = plt.subplots()
        ax.bar(busy_day.index, busy_day.values)
        plt.xticks(rotation=45)
        st.pyplot(fig)

    with col2:
        months_order = list(calendar.month_name)[1:]
        busy_month = helper.month_activity_map(selected_user, df).reindex(months_order)

        fig, ax = plt.subplots()
        ax.bar(busy_month.index, busy_month.values)
        plt.xticks(rotation=45)
        st.pyplot(fig)

    st.subheader("📊 Weekly Heatmap")
    heatmap = helper.activity_heatmap(selected_user, df)
    fig, ax = plt.subplots()
    sns.heatmap(heatmap, cmap="coolwarm", linewidths=0.5)
    st.pyplot(fig)

    st.markdown("---")

    # ================== BEST TIME ==================
    st.subheader("⏰ Best Time to Message")

    hour_data = helper.busiest_hour(selected_user, df)
    labels = [f"{h}:00" for h in hour_data.index]

    fig, ax = plt.subplots()
    ax.bar(labels, hour_data.values)
    plt.xticks(rotation=45)
    st.pyplot(fig)

    peak_hour = hour_data.idxmax()

    st.success(f"🔥 Most active time: {peak_hour}:00 - {peak_hour+1}:00")

    if peak_hour >= 18:
        st.info("📌 Peak usage is in the evening")
    elif peak_hour < 12:
        st.info("📌 Peak usage is in the morning")
    else:
        st.info("📌 Peak usage is in the afternoon")

    st.markdown("---")

    # ================== BUSY USERS ==================
    if selected_user == 'Overall':
        st.subheader("👥 Most Busy Users")

        x, new_df = helper.most_busy_users(df)

        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots()
            ax.bar(x.index, x.values)
            st.pyplot(fig)

        with col2:
            st.dataframe(new_df)

    st.markdown("---")

    # ================== WORD ANALYSIS ==================
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("☁️ Wordcloud")
        wc = helper.create_wordcloud(selected_user, df)
        fig, ax = plt.subplots()
        ax.imshow(wc)
        ax.axis("off")
        st.pyplot(fig)

    with col2:
        st.subheader("🧠 Most Common Words")
        common = helper.most_common_words(selected_user, df)
        fig, ax = plt.subplots()
        ax.barh(common[0], common[1])
        st.pyplot(fig)

    st.markdown("---")

    # ================== EMOJI ==================
    st.subheader("😂 Emoji Analysis")

    emoji_df = helper.emoji_helper(selected_user, df)

    col1, col2 = st.columns(2)

    with col1:
        st.dataframe(emoji_df)

    with col2:
        if not emoji_df.empty:
            emoji_df = emoji_df.sort_values(by='count')
            fig, ax = plt.subplots()
            ax.barh(emoji_df['emoji'], emoji_df['count'])
            st.pyplot(fig)

    st.markdown("---")

    # ================== SENTIMENT ==================
    st.subheader("🧠 Sentiment Analysis")

    sentiment_df = helper.sentiment_analysis(selected_user, df)

    col1, col2 = st.columns(2)

    with col1:
        st.dataframe(sentiment_df)

    with col2:
        fig, ax = plt.subplots()

        color_map = {
            "Positive": "green",
            "Negative": "red",
            "Neutral": "gray"
        }

        colors = [color_map[s] for s in sentiment_df['sentiment']]

        ax.bar(sentiment_df['sentiment'], sentiment_df['count'], color=colors)
        st.pyplot(fig)

    total = sentiment_df['count'].sum()
    positive = sentiment_df[sentiment_df['sentiment'] == 'Positive']['count'].sum()

    if total > 0:
        percentage = (positive / total) * 100

        if percentage > 60:
            st.success("😊 Chat is mostly positive")
        elif percentage < 30:
            st.error("😡 Chat has negative tone")
        else:
            st.info("😐 Chat is mostly neutral")

    st.markdown("---")

    # ================== INSIGHTS ==================
    st.subheader("🧠 Smart Insights")

    insights = helper.generate_insights(df)
    for i in insights:
        st.info(i)