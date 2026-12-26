"""Exception hierarchy so callers can distinguish failure modes."""


class ForestWatchError(Exception):
    """Base class for all project errors."""


class ConfigError(ForestWatchError):
    """Invalid or missing configuration."""


class DataAccessError(ForestWatchError):
    """Base class for external data access problems."""


class NetworkError(DataAccessError):
    """DNS / TLS / timeout / connection problems."""


class AuthError(DataAccessError):
    """Authentication or authorisation failure (401/403)."""


class CollectionUnavailableError(DataAccessError):
    """The requested STAC collection does not exist on the catalog."""


class EmptySearchError(DataAccessError):
    """The search succeeded but returned no usable scenes."""


class MissingAssetError(DataAccessError):
    """A STAC item lacks assets required for processing."""


class GeometryError(ForestWatchError):
    """Invalid AOI geometry or CRS problem."""


class AlignmentError(ForestWatchError):
    """Rasters are not on the same grid."""


class DatasetError(ForestWatchError):
    """Training dataset preparation / splitting problem."""


class ModelNotFoundError(ForestWatchError):
    """No checkpoint file at the given path."""


class ModelNotTrainedError(ForestWatchError):
    """Checkpoint is not a genuinely trained model on real data."""


class IncompatibleCheckpointError(ForestWatchError):
    """Checkpoint does not match the feature specification or architecture."""


class InsufficientDataError(ForestWatchError):
    """Not enough usable observations for change detection."""
