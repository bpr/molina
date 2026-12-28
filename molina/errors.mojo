"""What molina raises (`molina.errors`): `LinalgError`, with its kind."""


enum LinalgErrorKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Tells what went wrong, for a caller that handles some failures.

    The enum is open: later releases can add kinds, so a `match` over it needs a
    `case _` arm.
    """

    case shape
    """Sizes do not fit: of operands, a matrix that must be square, or a list."""
    case index
    """An index is out of range, given twice, or one where two are needed."""
    case value
    """An argument is outside the values it can have."""
    case structure
    """The arrays of a sparse matrix, or a permutation, are inconsistent."""
    case singular
    """A matrix is singular, or too close to it to be factored."""
    case not_definite
    """A matrix that must be positive definite is not."""
    case not_symmetric
    """A matrix that must be symmetric is not."""
    case not_converged
    """An iteration did not converge in the steps it may take."""
    case external
    """Code outside molina failed: Python, or an operator of the caller's."""
    case internal
    """A bug in molina."""

    comptime _enum_is_exhaustive = False


struct LinalgError(Copyable, Writable):
    """The failure of an operation of linear algebra.

    Examples:

    ```mojo
    from molina.dense import cholesky
    from molina.real_array import RealArray

    def is_positive_definite(A: RealArray) raises LinalgError -> Bool:
        try:
            _ = cholesky(A)
            return True
        except e:
            if e.kind == .not_definite:
                return False
            raise e^
    ```
    """

    var kind: LinalgErrorKind
    """What went wrong."""
    var message: String
    """The description, with the operation and the sizes or values."""

    def __init__(out self, kind: LinalgErrorKind, message: Some[Writable]):
        """Describes a failure.

        Args:
            kind: What went wrong.
            message: The description.
        """
        self.kind = kind
        self.message = String(message)

    def write_to(self, mut writer: Some[Writer]):
        """Writes the description, without the kind.

        Args:
            writer: Where to write.
        """
        writer.write(self.message)
