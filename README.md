# Movie Rating Analysis and Basic Movie Recommendation System Using Python

A beginner-friendly data science project that analyses movie ratings, builds a popularity-based movie recommender, and groups movies with K-Means clustering. The full analysis is in a single Jupyter Notebook, written in Python with Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn.

[Open the notebook](notebook/movie_rating_analysis_and_recommender.ipynb)

---

## Overview

Online rating data is easy to misread. A movie with one 5-star rating has a "perfect" average, and a movie rated by thousands of people cannot be compared with it fairly. This project looks at that problem in a real ratings dataset and works toward a fairer way of ranking movies.

**Project objectives**

- Clean, check and merge two datasets (ratings and movie titles).
- Explore rating patterns, popular movies, highly rated movies and user behaviour.
- Build a popularity-based recommender using a weighted rating formula.
- Group movies by their rating characteristics using K-Means clustering.
- Explain the results, limitations and possible improvements.

---

## Dataset

| File | Columns | Description |
|---|---|---|
| `Dataset.csv` | `user_id`, `item_id`, `rating`, `timestamp` | One row per rating (1 to 5 stars) |
| `Movie_Id_Titles.csv` | `item_id`, `title` | Movie ID to title lookup |

After cleaning, the data contains **100,000 ratings from 943 users on 1,682 movies**, collected between September 1997 and April 1998. Only about 6.3% of all possible user-movie pairs have a rating.

**Source:** [Add where you obtained the dataset and check its terms of use before publishing]

**Cleaning notes**
- No missing values, no duplicate rows, and every rating is between 1 and 5.
- Both files were merged on `item_id`, and the merge was checked to make sure no rows were lost.
- One user (ID 0) with only 3 ratings, all with the same timestamp, was removed because it looked like an addition to the 100,000-row dataset.
- 18 movie titles appear under two different IDs, so movies are grouped by both `item_id` and `title`.

---

## Tools and Libraries

- Python 3
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Google Colab / Jupyter Notebook

---

## Project Workflow

| Part | What was done |
|---|---|
| 1. Data loading and preprocessing | Loading, structure and quality checks, cleaning, merging |
| 2. Exploratory data analysis | Rating distribution, popular and highly rated movies, user behaviour, distribution of average ratings, rating count vs average rating |
| 3. Recommendation system | Weighted rating formula and a recommendation function |
| 4. K-Means clustering | Feature scaling, choosing k, clustering and interpreting the clusters |
| 5. Results and findings | Summary, limitations and future improvements |

---

## Methods

### Weighted rating (popularity-based recommender)

Movies are ranked with a weighted rating that combines each movie's own average with the overall average:

```
Weighted Rating = (v / (v + m)) × R + (m / (v + m)) × C
```

- `R` = the movie's average rating
- `v` = the movie's number of ratings
- `m` = minimum number of ratings required (100)
- `C` = overall average rating of all ratings (3.53)

Movies with few ratings are pulled toward the overall average, while movies with many ratings keep a score close to their own average.

### K-Means clustering

Movies were clustered using two features, the number of ratings and the average rating. Both were scaled with `StandardScaler` first, because the number of ratings is on a much larger scale than the average rating. The number of clusters (k = 3) was chosen using the elbow method and silhouette scores.

---

## Key Findings

### Exploratory data analysis

- **Ratings lean positive.** The overall mean is 3.53, 4 stars is the most common rating (34.2%), and 55.4% of ratings are 4 or 5 stars.
- **User activity is uneven.** The typical user gave 65 ratings (median), but the mean is 106. The most active 10% of users (94 people) gave about 32% of all ratings.
- **Averages from few ratings are unreliable.** 70 movies average exactly 1.0 and 10 average exactly 5.0, all with very few ratings. Movies with 5 or fewer ratings have averages spread about 2.5 times more widely than movies with 100 or more.
- **Movies with more ratings tend to have higher averages** (correlation 0.43).

![Rating distribution](images/rating distribution.png)

### Most popular vs highest rated

- The most-rated movies are mainly well-known 1990s films, led by *Star Wars* (583 ratings).
- The highest-rated movies (minimum 100 ratings) are mostly acclaimed classics such as *Schindler's List*, *Casablanca* and *Rear Window*.
- Only *Star Wars* appears in both top-10 lists. *Liar Liar* has 485 ratings but averages only 3.16, while *A Close Shave* averages 4.49 from 112 ratings.

![Top 10 most rated movies](images/top 10 popular.png)

### Recommendation system

Top 10 movies by weighted rating (`m = 100`, `C = 3.53`):

| Rank | Movie | Ratings | Average | Weighted rating |
|---|---|---|---|---|
| 1 | Star Wars (1977) | 583 | 4.358 | 4.237 |
| 2 | Schindler's List (1993) | 298 | 4.466 | 4.231 |
| 3 | Shawshank Redemption, The (1994) | 283 | 4.445 | 4.206 |
| 4 | Casablanca (1942) | 243 | 4.457 | 4.187 |
| 5 | Usual Suspects, The (1995) | 267 | 4.386 | 4.153 |
| 6 | Godfather, The (1972) | 413 | 4.283 | 4.136 |
| 7 | Silence of the Lambs, The (1991) | 390 | 4.290 | 4.135 |
| 8 | Raiders of the Lost Ark (1981) | 420 | 4.252 | 4.113 |
| 9 | Rear Window (1954) | 209 | 4.388 | 4.110 |
| 10 | Titanic (1997) | 350 | 4.246 | 4.087 |

Six of the ten movies in the average-only top 10 stay in this list. Four drop out and four movies with more ratings come in.

The notebook includes a `recommend_movies()` function that takes a movie title and returns popular recommendations. **This is a popularity-based system, not a personalized one.** It does not use the user's tastes or the content of the movie, and the title entered is only used to exclude that movie from the list.

![Top 10 recommended movies](images/top 10 recommended.png)

### K-Means clustering (k = 3)

| Cluster | Movies | Average number of ratings | Average rating | Description |
|---|---|---|---|---|
| 0 | 240 | 222.3 | 3.74 | Widely rated movies (118 to 583 ratings each) |
| 1 | 506 | 14.7 | 2.13 | Movies averaging 2.80 or lower, mostly with few ratings |
| 2 | 936 | 41.9 | 3.42 | A middle group, including movies with only 1 to 3 ratings |

Cluster 0 holds 14% of the movies but 53% of all ratings, and all 10 recommended movies are in it. The clusters split mainly on average rating (cluster 1 vs 2) and on number of ratings (cluster 2 vs 0). The silhouette score was about 0.44, and scores for other values of k were similar, so the groups are not sharply separated.

*Cluster numbers can differ between machines or library versions, so clusters were identified by their profiles, not their numbers.*

![K-Means clusters](images/kmeans clusters.png)

---

## How to Run

### Google Colab
1. Upload the two CSV files and the notebook to a folder in your Google Drive.
2. Open the notebook in Colab and run the cell that mounts Google Drive.
3. Update the folder path in the data-loading cell to match your Drive folder, then run all cells.

### Locally
1. Clone the repository and install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. Open the notebook in Jupyter and change the file paths in the data-loading cell to point to the `data/` folder (for example `data/Dataset.csv`).
3. Run all cells.

---

## Repository Structure

```
movie-rating-analysis/
├── README.md
├── requirements.txt
├── notebook/
│   └── movie_rating_analysis_and_recommender.ipynb
├── data/
│   ├── Dataset.csv
│   └── Movie_Id_Titles.csv
└── images/
    ├── rating distribution.png
    ├── top 10 popular.png
    ├── top 10 recommended.png
    └── kmeans clusters.png
```

---

## Limitations

- The recommender is not personalized and ignores what movies are about, since the data has no genre or plot information.
- The data is from 1997 and 1998, so it says nothing about current films or tastes.
- Only about 6% of user-movie pairs have a rating, and users chose which movies to rate, so ratings are skewed positive.
- The values of `m` (100) and the minimum rating count (100) are judgement calls, and different values change the rankings somewhat.
- K-Means used only two features, the number of ratings is strongly skewed, and the clusters overlap.
- A few heavy raters have more influence than typical users. For example, one user gave 737 ratings with an average of 1.83.
- The accuracy of the recommendations was not measured.

---

## Possible Future Improvements

- Build a personalized recommender, for example with collaborative filtering.
- Add genre or other movie information, if more data is available.
- Evaluate the recommender, for example by hiding some ratings and checking whether they are recovered.
- Test how sensitive the results are to `m` and to the number of clusters.
- Analyse how ratings change over time using the timestamp column.

---

## Author

Anushka Tamrakar
anushkatamrakar9@gmail.com

---

## License

The code in this repository is released under the [MIT License](LICENSE).

The datasets in the `data/` folder are not covered by this license. They belong to their original source (Kaggle link: https://www.kaggle.com/datasets/dev0914sharma/dataset) and remain subject to its terms.
