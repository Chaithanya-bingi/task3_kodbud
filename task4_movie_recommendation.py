import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── 1. Create Movie Dataset ────────────────────────────────────────────────
movies_data = {
    'movie_id': range(1, 31),
    'title': [
        'The Dark Knight', 'Inception', 'Interstellar', 'The Matrix',
        'Avengers Endgame', 'Iron Man', 'Thor Ragnarok', 'Black Panther',
        'Toy Story', 'Finding Nemo', 'The Lion King', 'Frozen',
        'Titanic', 'The Notebook', 'Pride and Prejudice', 'La La Land',
        'The Conjuring', 'Get Out', 'A Quiet Place', 'It',
        'Forrest Gump', 'The Shawshank Redemption', 'Goodfellas', 'The Godfather',
        'Jurassic Park', 'Avatar', 'Gravity', 'The Martian',
        'Joker', 'Fight Club'
    ],
    'genres': [
        'Action Crime Drama Thriller', 'Action SciFi Thriller Mystery',
        'Adventure Drama SciFi', 'Action SciFi Thriller',
        'Action Adventure SciFi Superhero', 'Action Adventure SciFi Superhero',
        'Action Adventure Comedy Superhero', 'Action Adventure SciFi Superhero',
        'Animation Adventure Comedy Family', 'Animation Adventure Comedy Family',
        'Animation Adventure Drama Family', 'Animation Adventure Comedy Family',
        'Drama Romance', 'Drama Romance', 'Drama Romance Comedy',
        'Drama Romance Music',
        'Horror Mystery Thriller', 'Horror Mystery Thriller',
        'Horror SciFi Thriller', 'Horror',
        'Drama Romance Comedy', 'Drama Crime', 'Crime Drama Thriller',
        'Crime Drama Thriller',
        'Action Adventure SciFi', 'Action Adventure SciFi Fantasy',
        'Drama SciFi Thriller', 'Adventure Drama SciFi',
        'Crime Drama Thriller', 'Drama Mystery Thriller'
    ],
    'description': [
        'Batman fights the Joker a criminal mastermind in Gotham city action thriller',
        'A thief enters dreams to steal secrets in a mind bending thriller',
        'Astronauts travel through wormhole to save humanity in space drama',
        'A hacker discovers reality is a simulation in sci-fi action film',
        'Superheroes unite to reverse destruction caused by powerful villain',
        'Billionaire builds powered armor suit to become superhero',
        'Thor must defeat his sister with help from Hulk and Loki',
        'African king defends his kingdom using advanced technology',
        'Toys come alive when humans leave adventure comedy family',
        'A clownfish searches the ocean to find his missing son',
        'A lion cub grows up to reclaim his kingdom from evil uncle',
        'A princess with ice powers goes on adventure with her sister',
        'Epic love story on the ill-fated RMS Titanic romance drama',
        'Two people fall in love after meeting through letters romance',
        'A woman navigates society and romance in regency era England',
        'An aspiring actress and jazz musician fall in love in Los Angeles',
        'Paranormal investigators help a family terrorized by dark presence',
        'A black man visits his white girlfriends parents with dark secret',
        'A family struggles to survive creatures that hunt by sound',
        'A group of children face an evil clown that feeds on fear',
        'The life story of a man with low IQ who witnesses history',
        'Two imprisoned men bond and find hope in this prison drama',
        'Henry Hill rises and falls in the New York mob crime thriller',
        'The aging patriarch of a crime dynasty transfers control to his son',
        'Scientists create dinosaurs in a theme park that goes terribly wrong',
        'A soldier falls in love with a native on an alien moon planet',
        'An astronaut struggles to survive alone in space after accident',
        'An astronaut stranded on Mars struggles to survive and signal Earth',
        'Failed comedian Arthur Fleck descends into madness becoming Joker',
        'An insomniac forms an underground fight club with soap salesman'
    ],
    'rating': [9.0, 8.8, 8.6, 8.7, 8.4, 7.9, 7.9, 7.3,
               8.3, 8.1, 8.5, 7.4, 7.8, 7.9, 7.8, 8.0,
               7.5, 7.7, 7.5, 6.9, 8.8, 9.3, 8.7, 9.2,
               8.1, 7.9, 7.7, 8.0, 8.4, 8.8],
    'year': [2008, 2010, 2014, 1999, 2019, 2008, 2017, 2018,
             1995, 2003, 1994, 2013, 1997, 2004, 2005, 2016,
             2013, 2017, 2018, 2017, 1994, 1994, 1990, 1972,
             1993, 2009, 2013, 2015, 2019, 1999]
}

df = pd.DataFrame(movies_data)

# ── 2. Build Recommendation Engine ────────────────────────────────────────
# Combine genres + description for rich content features
df['content'] = df['genres'] + ' ' + df['description']

tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
tfidf_matrix = tfidf.fit_transform(df['content'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Index map for fast lookup
indices = pd.Series(df.index, index=df['title']).drop_duplicates()

def recommend(title, n=5):
    """Return top N recommended movies for a given title."""
    if title not in indices:
        return f"Movie '{title}' not found in dataset."
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]  # exclude self
    movie_indices = [i[0] for i in sim_scores]
    scores       = [round(i[1], 3) for i in sim_scores]
    result = df.iloc[movie_indices][['title','genres','rating','year']].copy()
    result['similarity_score'] = scores
    return result

# ── 3. Run Recommendations ─────────────────────────────────────────────────
test_movies = ['The Dark Knight', 'Toy Story', 'Titanic', 'Interstellar', 'The Conjuring']

print("=" * 60)
print("   🎬 MOVIE RECOMMENDATION SYSTEM (Content-Based)")
print("=" * 60)

all_recs = {}
for movie in test_movies:
    recs = recommend(movie, n=5)
    all_recs[movie] = recs
    print(f"\n🎥 If you liked  ➜  '{movie}'")
    print("-" * 50)
    print(recs[['title','genres','rating','similarity_score']].to_string(index=False))

# ── 4. Visualizations ─────────────────────────────────────────────────────
BG    = '#0d1117'
AX_BG = '#161b22'
TEXT  = 'white'

plt.rcParams.update({
    'text.color': TEXT, 'axes.labelcolor': TEXT,
    'xtick.color': TEXT, 'ytick.color': TEXT,
    'figure.facecolor': BG, 'axes.facecolor': AX_BG
})

fig = plt.figure(figsize=(22, 24))
fig.patch.set_facecolor(BG)

def style(ax, title, xlabel='', ylabel=''):
    ax.set_facecolor(AX_BG)
    ax.set_title(title, fontsize=13, fontweight='bold', color=TEXT, pad=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    for spine in ax.spines.values():
        spine.set_edgecolor('#444')

# Chart 1: Cosine Similarity Heatmap (Top 12 movies) ──────────────────────
ax1 = fig.add_subplot(3, 2, (1, 2))
top12 = df.head(12)['title'].tolist()
idx12 = [indices[t] for t in top12]
sim12 = cosine_sim[np.ix_(idx12, idx12)]
short = [t[:18] for t in top12]
sns.heatmap(sim12, xticklabels=short, yticklabels=short,
            cmap='YlOrRd', annot=True, fmt='.2f',
            ax=ax1, linewidths=0.5,
            annot_kws={'size': 8},
            cbar_kws={'label': 'Similarity Score'})
ax1.set_title('🔥 Cosine Similarity Heatmap – Top 12 Movies',
              fontsize=13, fontweight='bold', color=TEXT, pad=12)
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=35, ha='right', fontsize=8)
plt.setp(ax1.yaxis.get_majorticklabels(), fontsize=8)

# Chart 2: Recommendations for "The Dark Knight" ───────────────────────────
ax2 = fig.add_subplot(3, 2, 3)
recs_dk = all_recs['The Dark Knight']
colors = sns.color_palette('Blues_r', len(recs_dk))
bars = ax2.barh(recs_dk['title'][::-1], recs_dk['similarity_score'][::-1], color=colors)
style(ax2, "🦇 'The Dark Knight' – Top Recommendations", 'Similarity Score')
for bar, val in zip(bars, recs_dk['similarity_score'][::-1]):
    ax2.text(val + 0.002, bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', color=TEXT, fontsize=9)

# Chart 3: Recommendations for "Toy Story" ────────────────────────────────
ax3 = fig.add_subplot(3, 2, 4)
recs_ts = all_recs['Toy Story']
colors2 = sns.color_palette('Greens_r', len(recs_ts))
bars2 = ax3.barh(recs_ts['title'][::-1], recs_ts['similarity_score'][::-1], color=colors2)
style(ax3, "🧸 'Toy Story' – Top Recommendations", 'Similarity Score')
for bar, val in zip(bars2, recs_ts['similarity_score'][::-1]):
    ax3.text(val + 0.002, bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', color=TEXT, fontsize=9)

# Chart 4: Genre Distribution ──────────────────────────────────────────────
ax4 = fig.add_subplot(3, 2, 5)
all_genres = []
for g in df['genres']:
    all_genres.extend(g.split())
genre_counts = pd.Series(all_genres).value_counts().head(10)
ax4.barh(genre_counts.index[::-1], genre_counts.values[::-1],
         color=sns.color_palette('magma', 10))
style(ax4, '🎭 Genre Distribution in Dataset', 'Number of Movies')

# Chart 5: Rating Distribution ────────────────────────────────────────────
ax5 = fig.add_subplot(3, 2, 6)
ax5.hist(df['rating'], bins=10, color='#4fc3f7', edgecolor='#0d1117', alpha=0.85)
style(ax5, '⭐ Movie Rating Distribution', 'Rating', 'Count')
ax5.axvline(df['rating'].mean(), color='#ffa726', linewidth=2,
            linestyle='--', label=f"Avg: {df['rating'].mean():.1f}")
ax5.legend(facecolor=AX_BG, edgecolor='#555', labelcolor=TEXT)

fig.suptitle('🎬 Movie Recommendation System – Content-Based Filtering',
             fontsize=18, fontweight='bold', color=TEXT, y=0.999)
plt.tight_layout(rect=[0, 0, 1, 0.999])
plt.savefig('movie_recommendation.png', dpi=150,
            bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()

print("\n\n✅ Movie Recommendation Chart saved successfully!")
print(f"\n📊 Dataset Stats:")
print(f"   Total Movies  : {len(df)}")
print(f"   Genres covered: Drama, Action, Horror, Romance, SciFi, Animation & more")
print(f"   Avg Rating    : {df['rating'].mean():.2f}")
