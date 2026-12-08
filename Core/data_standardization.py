"""Training-only standardization and conversion of predictions to response units."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DataStandardization:
    standardize_x: bool
    standardize_y: bool
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: float
    y_scale: float

    @classmethod
    def fit(cls, X_train, Y_train, *, standardize_x=False, standardize_y=False):
        for name,value in (('standardize_x',standardize_x),('standardize_y',standardize_y)):
            if not isinstance(value,(bool,np.bool_)):
                raise ValueError(f'{name} must be True or False.')
        X=np.asarray(X_train,dtype=float)
        y=np.asarray(Y_train,dtype=float).reshape(-1)
        if X.ndim!=2 or len(X)==0 or len(X)!=len(y):
            raise ValueError('Standardization requires nonempty X_train (n,p) and Y_train (n,).')
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('Training data must contain finite values.')
        x_mean=np.mean(X,axis=0) if standardize_x else np.zeros(X.shape[1])
        x_scale=np.std(X,axis=0,ddof=0) if standardize_x else np.ones(X.shape[1])
        x_scale=np.where(x_scale==0.,1.,x_scale)
        y_mean=float(np.mean(y)) if standardize_y else 0.
        y_scale=float(np.std(y,ddof=0)) if standardize_y else 1.
        if y_scale==0.:
            y_scale=1.
        return cls(bool(standardize_x),bool(standardize_y),x_mean,x_scale,y_mean,y_scale)

    def transform_x(self, X):
        return (np.asarray(X,dtype=float)-self.x_mean)/self.x_scale

    def transform_y(self, Y):
        return (np.asarray(Y,dtype=float)-self.y_mean)/self.y_scale

    def as_dict(self):
        return {
            'standardize_x':self.standardize_x,'standardize_y':self.standardize_y,
            'fit_on':'training_data_only','standard_deviation_ddof':0,
            'x_mean':self.x_mean.tolist(),'x_scale':self.x_scale.tolist(),
            'y_mean':self.y_mean,'y_scale':self.y_scale,
            'constant_columns':'centered with scale 1',
            'prediction_and_metric_units':'original_y',
            'sampled_parameter_units':{
                'inputs':'standardized_x' if self.standardize_x else 'original_x',
                'response':'standardized_y' if self.standardize_y else 'original_y',
            },
        }


def restore_predictive_moments(mean, variance_or_covariance, response_mean=0., response_scale=1.):
    """Undo response centering/scaling for a conditional predictive distribution."""
    if not np.isfinite(response_mean) or not np.isfinite(response_scale) or response_scale<=0:
        raise ValueError('Response offset must be finite and response scale must be positive.')
    return (np.asarray(mean)*response_scale+response_mean,
            np.asarray(variance_or_covariance)*response_scale**2)
