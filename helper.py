from urlextract import URLExtract
from wordcloud import WordCloud
import pandas as pd
from collections import Counter
import emoji
from textblob import TextBlob

extractor = URLExtract()

# ================== FETCH STATS ==================
def fetch_stats(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    num_messages = df.shape[0]

    words = []
    for message in df['message']:
        if isinstance(message, str):
            words.extend(message.split())

    num_media_messages = df[df['message'].str.contains('Media omitted', na=False)].shape[0]

    links = []
    for message in df['message']:
        if isinstance(message, str):
            links.extend(extractor.find_urls(message))

    return num_messages, len(words), num_media_messages, len(links)

# ================== MOST BUSY USERS ==================
def most_busy_users(df):
    x = df['user'].value_counts().head()

    df_percent = round(
        (df['user'].value_counts() / df.shape[0]) * 100, 2
    ).reset_index().rename(columns={'index': 'name', 'user': 'percent'})

    return x, df_percent

# ================== WORDCLOUD ==================
def create_wordcloud(selected_user, df):

    with open('stop_hinglish.txt', encoding='utf-8') as f:
        stop_words = set(f.read().split())

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    temp = df[df['user'] != 'group_notification']
    temp = temp[~temp['message'].str.contains('Media omitted', na=False)]
    temp = temp.copy()

    def remove_stop_words(message):
        return " ".join([word for word in message.lower().split() if word not in stop_words])

    wc = WordCloud(width=500, height=500, min_font_size=10, background_color='white')

    temp['message'] = temp['message'].apply(remove_stop_words)

    return wc.generate(temp['message'].str.cat(sep=" "))

# ================== MOST COMMON WORDS ==================
def most_common_words(selected_user, df):

    with open('stop_hinglish.txt', encoding='utf-8') as f:
        stop_words = set(f.read().split())

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    temp = df[df['user'] != 'group_notification']
    temp = temp[~temp['message'].str.contains('Media omitted', na=False)]

    words = []

    for message in temp['message']:
        for word in message.lower().split():
            if word not in stop_words:
                words.append(word)

    return pd.DataFrame(Counter(words).most_common(20))

# ================== EMOJI ==================
def emoji_helper(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    emojis = []

    for message in df['message']:
        if isinstance(message, str):
            emojis.extend([c for c in message if c in emoji.EMOJI_DATA])

    emoji_counts = Counter(emojis)

    return pd.DataFrame(emoji_counts.most_common(10), columns=['emoji', 'count'])

# ================== TIMELINES ==================
def monthly_timeline(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    timeline = df.groupby(['year', 'month_num', 'month']).count()['message'].reset_index()

    time = []
    for i in range(timeline.shape[0]):
        time.append(timeline['month'][i] + "-" + str(timeline['year'][i]))

    timeline['time'] = time

    return timeline

def daily_timeline(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df.groupby('only_date').count()['message'].reset_index()

# ================== ACTIVITY ==================
def week_activity_map(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['day_name'].value_counts()

def month_activity_map(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['month'].value_counts()

def activity_heatmap(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df.pivot_table(index='day_name', columns='period', values='message', aggfunc='count').fillna(0)

# ================== NEW FEATURES ==================

def busiest_hour(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    return df['hour'].value_counts().sort_index()

def generate_insights(df):

    insights = []

    insights.append(f"👤 Most active user: {df['user'].value_counts().idxmax()}")
    insights.append(f"📅 Most active day: {df['day_name'].value_counts().idxmax()}")
    insights.append(f"📆 Most active month: {df['month'].value_counts().idxmax()}")
    insights.append(f"⏰ Peak hour: {df['hour'].value_counts().idxmax()}:00")

    return insights

def sentiment_analysis(selected_user, df):

    if selected_user != 'Overall':
        df = df[df['user'] == selected_user]

    sentiments = []

    for message in df['message']:
        if isinstance(message, str):
            score = TextBlob(message).sentiment.polarity

            if score > 0:
                sentiments.append("Positive")
            elif score < 0:
                sentiments.append("Negative")
            else:
                sentiments.append("Neutral")

    sentiment_df = pd.DataFrame(Counter(sentiments).items(), columns=['sentiment', 'count'])

    return sentiment_df