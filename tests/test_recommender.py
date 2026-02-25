# tests/test_recommender.py
"""
Tests for recommender module.
"""

import numpy as np
import pandas as pd
import pytest

from src.recommender import MovieRecommender
from src.feature_engine import FeatureEngine


@pytest.fixture
def sample_movies_df():
    """Create sample movies DataFrame."""
    return pd.DataFrame({
        'id': [1, 2, 3, 4, 5],
        'title': ['Action Movie', 'Similar Action', 'Different Genre', 'Another Action', 'Comedy Film'],
        'overview': ['Action packed', 'Action adventure', 'Romantic story', 'Action thriller', 'Funny movie'],
        'genres_str': ['Action', 'Action', 'Romance', 'Action', 'Comedy'],
        'keywords_str': ['fight', 'battle', 'love', 'war', 'laugh'],
        'cast_str': ['Actor A', 'Actor B', 'Actor C', 'Actor A', 'Actor D'],
        'director': ['Director X', 'Director X', 'Director Y', 'Director Z', 'Director W'],
        'genres_list': [['Action'], ['Action'], ['Romance'], ['Action'], ['Comedy']],
        'keywords_list': [['fight'], ['battle'], ['love'], ['war'], ['laugh']],
        'cast_list': [['Actor A'], ['Actor B'], ['Actor C'], ['Actor A'], ['Actor D']],
        'vote_average': [8.0, 7.5, 6.0, 7.0, 7.0],
        'vote_count': [1000, 800, 500, 600, 900],
        'release_date': pd.to_datetime(['2020-01-01'] * 5)
    })


@pytest.fixture
def fitted_recommender(sample_movies_df):
    """Create and fit a recommender."""
    recommender = MovieRecommender(FeatureEngine(max_features=50))
    recommender.fit(sample_movies_df)
    return recommender


def test_fit(fitted_recommender, sample_movies_df):
    """Test fitting the recommender."""
    assert fitted_recommender.movies_df is not None
    assert fitted_recommender.cosine_sim is not None
    assert fitted_recommender.title_to_idx is not None
    assert len(fitted_recommender.title_to_idx) == len(sample_movies_df)


def test_get_recommendations(fitted_recommender):
    """Test getting recommendations."""
    recs = fitted_recommender.get_recommendations("Action Movie", n=3)
    
    assert len(recs) == 3
    assert all(isinstance(r, dict) for r in recs)
    assert all('title' in r for r in recs)
    assert all('similarity_score' in r for r in recs)
    
    # Should not include the query movie itself
    titles = [r['title'] for r in recs]
    assert 'Action Movie' not in titles


def test_get_recommendations_case_insensitive(fitted_recommender):
    """Test case-insensitive title matching."""
    recs1 = fitted_recommender.get_recommendations("action movie", n=2)
    recs2 = fitted_recommender.get_recommendations("ACTION MOVIE", n=2)
    
    assert len(recs1) == len(recs2)
    assert [r['title'] for r in recs1] == [r['title'] for r in recs2]


def test_get_recommendations_partial_match(fitted_recommender):
    """Test partial title matching."""
    # Should match "Action Movie" with just "Action"
    recs = fitted_recommender.get_recommendations("Action", n=2)
    assert len(recs) > 0


def test_get_recommendations_not_found(fitted_recommender):
    """Test handling of non-existent movie."""
    with pytest.raises(ValueError, match="not found"):
        fitted_recommender.get_recommendations("NonExistentMovie12345")


def test_get_recommendations_invalid_count(fitted_recommender):
    """Test validation of count parameter."""
    with pytest.raises(ValueError):
        fitted_recommender.get_recommendations("Action Movie", n=0)
    
    with pytest.raises(ValueError):
        fitted_recommender.get_recommendations("Action Movie", n=-1)


def test_get_recommendations_hybrid(fitted_recommender):
    """Test hybrid scoring."""
    recs = fitted_recommender.get_recommendations(
        "Action Movie", 
        n=3, 
        hybrid=True,
        rating_weight=0.3
    )
    
    assert all('hybrid_score' in r for r in recs)
    assert all(r['hybrid_score'] is not None for r in recs)


def test_get_genre_recommendations(fitted_recommender):
    """Test genre-based recommendations."""
    recs = fitted_recommender.get_genre_recommendations("Action", n=3)
    
    assert len(recs) > 0
    assert all('Action' in r['genres'] for r in recs)
    # Should be sorted by rating
    ratings = [r['vote_average'] for r in recs]
    assert ratings == sorted(ratings, reverse=True)


def test_get_genre_recommendations_multiple(fitted_recommender):
    """Test multiple genre recommendations."""
    recs = fitted_recommender.get_genre_recommendations(["Action", "Comedy"], n=5)
    assert isinstance(recs, list)


def test_search_movies(fitted_recommender):
    """Test movie search."""
    results = fitted_recommender.search_movies("Action", limit=10)
    
    assert len(results) > 0
    assert all('Action' in r['title'] for r in results)


def test_get_movie_details(fitted_recommender):
    """Test getting movie details."""
    details = fitted_recommender.get_movie_details(1)
    
    assert details is not None
    assert details['id'] == 1
    assert 'title' in details
    assert 'overview' in details


def test_get_movie_details_not_found(fitted_recommender):
    """Test getting details for non-existent movie."""
    details = fitted_recommender.get_movie_details(99999)
    assert details is None