# tests/test_api.py
"""
Tests for API endpoints.
"""

import pytest
from fastapi.testclient import TestClient

# Import after ensuring src is in path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api import app, lifespan
from src.recommender import MovieRecommender
from src.feature_engine import FeatureEngine
import pandas as pd


# Create a mock recommender for testing
@pytest.fixture
def mock_recommender():
    """Create a mock recommender with sample data."""
    df = pd.DataFrame({
        'id': [1, 2, 3],
        'title': ['Test Movie', 'Similar Movie', 'Different Movie'],
        'overview': ['Test overview', 'Similar overview', 'Different overview'],
        'genres_str': ['Action', 'Action', 'Comedy'],
        'keywords_str': ['test', 'similar', 'different'],
        'cast_str': ['Actor1', 'Actor2', 'Actor3'],
        'director': ['Director1', 'Director1', 'Director2'],
        'genres_list': [['Action'], ['Action'], ['Comedy']],
        'keywords_list': [['test'], ['similar'], ['different']],
        'cast_list': [['Actor1'], ['Actor2'], ['Actor3']],
        'vote_average': [8.0, 7.5, 7.0],
        'vote_count': [100, 80, 90],
        'release_date': pd.to_datetime(['2020-01-01'] * 3)
    })
    
    recommender = MovieRecommender(FeatureEngine(max_features=10))
    recommender.fit(df)
    return recommender


@pytest.fixture
def client(mock_recommender, monkeypatch):
    """Create test client with mocked recommender."""
    # Mock the global recommender
    import src.api as api_module
    monkeypatch.setattr(api_module, "recommender", mock_recommender)
    
    return TestClient(app)


def test_health_check(client):
    """Test health check endpoint."""
    response = client.get("/api/health")
    assert response.status_code == 200
    
    data = response.json()
    assert data['success'] is True
    assert 'status' in data['data']
    assert data['data']['status'] == 'healthy'


def test_get_recommendations(client):
    """Test recommendations endpoint."""
    response = client.get("/api/recommend?movie=Test%20Movie&count=2")
    assert response.status_code == 200
    
    data = response.json()
    assert data['success'] is True
    assert len(data['data']) <= 2
    assert data['meta']['query'] == 'Test Movie'


def test_get_recommendations_not_found(client):
    """Test recommendations for non-existent movie."""
    response = client.get("/api/recommend?movie=NonExistentMovie123&count=5")
    assert response.status_code == 404
    
    data = response.json()
    assert 'detail' in data


def test_get_recommendations_hybrid(client):
    """Test hybrid scoring parameter."""
    response = client.get("/api/recommend?movie=Test%20Movie&count=2&hybrid=true")
    assert response.status_code == 200
    
    data = response.json()
    assert data['meta']['hybrid'] is True


def test_get_genre_recommendations(client):
    """Test genre recommendations endpoint."""
    response = client.get("/api/recommend/genre?genre=Action&count=5")
    assert response.status_code == 200
    
    data = response.json()
    assert data['success'] is True
    assert 'genres' in data['meta']


def test_get_genre_recommendations_multiple(client):
    """Test multiple genre recommendations."""
    response = client.get("/api/recommend/genre?genre=Action,Comedy&count=5")
    assert response.status_code == 200
    
    data = response.json()
    assert 'Action' in data['meta']['genres']
    assert 'Comedy' in data['meta']['genres']


def test_search_movies(client):
    """Test movie search endpoint."""
    response = client.get("/api/movies?q=Test&limit=10")
    assert response.status_code == 200
    
    data = response.json()
    assert data['success'] is True
    assert data['meta']['query'] == 'Test'


def test_get_movie_details(client):
    """Test movie details endpoint."""
    response = client.get("/api/movies/1")
    assert response.status_code == 200
    
    data = response.json()
    assert data['success'] is True
    assert data['data']['id'] == 1


def test_get_movie_details_not_found(client):
    """Test movie details for non-existent ID."""
    response = client.get("/api/movies/99999")
    assert response.status_code == 404


def test_invalid_count_parameter(client):
    """Test validation of count parameter."""
    response = client.get("/api/recommend?movie=Test&count=0")
    assert response.status_code == 422  # Validation error
    
    response = client.get("/api/recommend?movie=Test&count=100")
    assert response.status_code == 422  # Exceeds max