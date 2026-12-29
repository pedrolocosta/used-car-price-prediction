import numpy as np
import pandas as pd

from collections import Counter

def dataset_overview(
        dataframe: pd.DataFrame
    ) -> pd.DataFrame: 

    '''
    Generate a structural overview of a DataFrame
    '''

    ds = pd.DataFrame({
        'dtype': dataframe.dtypes,
        'non_null_count': dataframe.count(),
        'missing_count': dataframe.isna().sum(),
        'missing_pct': (dataframe.isna().mean()*100).round(2),
        'unique_count': dataframe.nunique(),
    }).rename_axis('feature').reset_index()

    return ds

def validate_feature_classification(
        dataframe: pd.DataFrame,
        numerical_features: list,
        categorical_features: list,
        temporal_features: list
):
    '''
    Validate the completeness, validity and uniqueness of feature classification.
    '''

    all_classified = (
        numerical_features
        + categorical_features
        + temporal_features
    )

    # Creating sets
    dataset_columns = set(dataframe.columns)
    classified_columns = set(all_classified)

    # Evaluating the sets
    missing = dataset_columns - classified_columns
    unexpected = classified_columns - dataset_columns
    duplicates = [
        column
        for column, count in Counter(all_classified).items()
        if count > 1
    ]

    assert not (missing or unexpected or duplicates), (
        f'\nMissing: {missing}.'
        f'\nUnexpected: {unexpected}.'
        f'\nDuplicates: {duplicates}.'
    )

    return 'Feature classification sucessfully validated.'

def numerical_overview(
        dataframe: pd.DataFrame,
        features: list[str]
) -> pd.DataFrame:
    
    '''
    Generate a statistical overview of numerical features.
    '''

    data = dataframe[features]

    overview = data.describe(
        percentiles=[0.01, 0.05, 0.25, 0.75, 0.95, 0.99]
    ).T

    overview['median'] = data.median()
    overview['iqr'] = data.quantile(0.75) - data.quantile(0.25)
    overview['skewness'] = data.skew()
    overview['kurtosis'] = data.kurt()
    overview['unique_count'] = data.nunique()
    overview['zero_count'] = (data == 0).sum()
    overview['zero_all_data_pct'] = (
        overview['zero_count'] / len(data) * 100
    )
    overview['zero_non_miss_pct'] = (
            overview['zero_count'] /
            data.count().replace(0, np.nan) * 100
        )
    overview['lower_fence'] = (
        overview['25%'] - (1.5 * (overview['iqr']))
    )
    overview['lower_fence_pct'] = (
        (data < overview['lower_fence']).mean()*100
    )
    overview['upper_fence'] = (
        overview['75%'] + (1.5 * (overview['iqr']))
    )
    overview['upper_fence_pct'] = (
        (data > overview['upper_fence']).mean()*100
    )
    overview = overview[[
        'count', 'mean', 'median',
        'std', 'iqr',
        'skewness', 'kurtosis',
        '1%', '5%', '25%', '75%', '95%', '99%',
        'min', 'max', 'zero_count', 'zero_all_data_pct', 'zero_non_miss_pct',
        'unique_count',
        'lower_fence', 'lower_fence_pct', 'upper_fence', 'upper_fence_pct'
    ]]

    return overview.T

def categorical_overview(
        dataframe: pd.DataFrame,
        features: list[str]
) -> pd.DataFrame:
    '''
    Generate a statistical overview of categorical features.
    '''
    
    data = dataframe[features]

    mode_count =  data.apply(
        lambda x: x.value_counts().max()
    ).fillna(0)
    
    overview = pd.DataFrame({
        'unique_count': data.nunique(),
        'missing_count': data.isna().sum(),
        'missing_pct': (
            data.isna().mean()*100
        ).round(2),
        'mode': data.mode().reindex([0]).iloc[0],
        'mode_count': mode_count,
        'mode_pct': (mode_count / len(data) * 100).where(mode_count >0
        )
    }).rename_axis('feature').reset_index()
        
    return overview

def datetime_overview(
        dataframe: pd.DataFrame,
        features: list[str],
        data_format: str
) -> pd.DataFrame:
    '''
    Generate a structural overview of datetime features.
    '''

    date = dataframe[features].copy()

    parsed_dates = date.apply(
        pd.to_datetime,
        format=data_format,
        errors='coerce'
    ) 

    overview = pd.DataFrame({
        'original_missing_count': date.isna().sum(),
        'invalid_date_count': (
            date.notna() & parsed_dates.isna()
        ).sum(),
        'unique_count': parsed_dates.nunique(),
        'min_date': parsed_dates.min(),
        'max_date': parsed_dates.max(),
        'date_range_days': (
            parsed_dates.max() - parsed_dates.min()
        ).dt.days,
    }).rename_axis('feature')


    return overview.T

def conditions_overview(
        conditions: pd.DataFrame
) -> pd.DataFrame:
    '''
    Quantify violations of predefined Boolean validation
    conditions relative to the entire dataset.
    '''

    overview = pd.DataFrame({
        'count': conditions.sum(),
        'percentage': conditions.sum() / len(conditions) * 100
    }).rename_axis('condition')

    return overview

def grouped_numerical_overview(
        dataframe: pd.DataFrame,
        group_feature: str,
        numerical_feature: str
) -> pd.DataFrame:
    '''
    Generate a descriptive statistical overview of a 
    numerical feature grouped by another feature.
    '''

    overview = dataframe.groupby(group_feature)[numerical_feature].agg(
        observations='size',
        mean_price='mean',
        median_price='median',
        q1=lambda x: x.quantile(0.25),
        q3=lambda x: x.quantile(0.75)
    )
    
    overview['observations_pct'] = (
        overview['observations'] / len(dataframe) * 100
    ).round(4)

    overview['iqr'] = (
        overview['q3'] - overview['q1']
    )

    overview = overview[[
        'observations',
        'observations_pct',
        'mean_price',
        'median_price',
        'q1',
        'q3',
        'iqr'
    ]]

    overview.sort_values(
        'median_price', 
        ascending=False,
        inplace=True
    )

    return overview

