# Airbnb Hotel Booking Analysis

## Problem Statement
Analyze NYC Airbnb data to understand booking dynamics, pricing patterns, host/guest behavior, and generate interactive insights for data-driven decision making in the hospitality industry.

## Features Implemented

### 🎯 **Core Analytics**
- **Predictive Models**: Linear Regression & Random Forest with cross-validation
- **Performance Metrics**: RMSE, MAE, R² scores with feature importance analysis
- **Data Preprocessing**: Outlier removal, missing value handling, feature engineering

### 🤖 **AI-Powered Recommendations**
- **Content-Based Filtering**: Nearest neighbors algorithm for similar listings
- **Dynamic Pricing**: AI-suggested pricing based on reviews and availability
- **Personalized Suggestions**: Find listings similar to user preferences

### 🗺️ **Geospatial Analysis**
- **Interactive Maps**: Folium-based maps with marker clusters
- **Location Insights**: Neighborhood-based analysis and heatmaps
- **Geographic Filtering**: Filter by borough and neighborhood

### 📊 **Interactive Visualizations**
- **Real-time Charts**: Plotly-powered interactive graphs
- **Distribution Analysis**: Price, review, and availability distributions
- **Comparative Analysis**: Room type and neighborhood comparisons

### 🔧 **Smart Data Handling**
- **Robust Data Loading**: Multiple fallback sources (local, Google Drive, sample data)
- **Sample Data Generation**: 5,000 realistic listings when external data unavailable
- **Column Detection**: Automatic detection and mapping of price/location columns
- **Error Recovery**: Graceful handling of malformed data and missing columns

## Project Structure
```
vois_project1/
├── app.py                    # Main Streamlit web application
├── requirements.txt          # Python dependencies
├── README.md                # This file
└── Airbnb_Open_Data.csv     # Dataset (optional - app generates sample data)
```

## Quick Start

### 1. Setup Environment (Windows PowerShell)
```powershell
# Navigate to project directory
cd C:\vois_project1

# Create virtual environment
py -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Application
```powershell
# Start the Streamlit web app
python -m streamlit run app.py
```

### 3. Access the Application
- **Local URL**: http://localhost:8501
- **Network URL**: http://192.168.1.111:8501 (accessible from other devices on your network)

## Application Features

### 📱 **Interactive Dashboard**
- **Summary Tab**: Dataset overview with key metrics and statistics
- **Explore Tab**: Interactive charts and distribution analysis
- **Models Tab**: Predictive model performance and feature importance
- **Recommendations Tab**: AI-powered listing recommendations
- **Map Tab**: Interactive geospatial visualization

### ⚙️ **Sidebar Controls**
- **Data Options**: Toggle outlier removal and model training dataset
- **Filters**: Filter by neighborhood group and room type
- **Data Info**: Expandable section with dataset information

### 🛡️ **Robust Data Handling**
- **Automatic Fallbacks**: Uses sample data if external sources fail
- **Column Detection**: Automatically finds and maps price/location columns
- **Error Recovery**: Handles malformed CSV files and missing data gracefully

## Data Sources
1. **Primary**: Local `Airbnb_Open_Data.csv` file
2. **Secondary**: Google Drive URL (if local file not available)
3. **Fallback**: Generated sample dataset with 5,000 realistic listings

## Technical Stack
- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Maps**: Folium
- **Caching**: Streamlit cache for performance

## Sample Data Features
When using generated sample data, the app includes:
- **5,000 listings** across NYC boroughs
- **Realistic pricing** ($50-$1000 range)
- **Geographic coordinates** for Manhattan, Brooklyn, Queens, Bronx, Staten Island
- **Complete feature set** including reviews, availability, host information
- **Diverse room types** and cancellation policies

## Troubleshooting

### Common Issues
1. **"No options to select" in filters**: Dataset too small - app will generate sample data
2. **"Latitude/Longitude not found"**: Missing coordinate columns - sample data includes proper coordinates
3. **"No price column found"**: Missing price data - sample data includes realistic pricing

### Performance Tips
- Use sidebar filters to reduce dataset size for faster processing
- Enable "Use full dataset for models" for better model performance
- Clear browser cache if experiencing display issues

## Future Enhancements
- Real-time data integration
- Advanced ML models (XGBoost, Neural Networks)
- Sentiment analysis of reviews
- Market trend analysis
- Host performance analytics
- Guest behavior prediction
