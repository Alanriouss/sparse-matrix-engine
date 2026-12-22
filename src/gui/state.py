"""Small, UI-independent state holder for the GUI matrix workflow."""

from src.core import CSRMatrix


class MatrixState:
    """Keep the loaded input matrix separate from the latest operation result."""

    def __init__(self):
        self.input_matrix = None
        self.operation_result = None

    @property
    def displayed_matrix(self):
        """Return A^T after transpose; otherwise return the original input A."""
        if isinstance(self.operation_result, CSRMatrix):
            return self.operation_result
        return self.input_matrix

    def load_success(self, matrix):
        """Replace input only after the caller has parsed and built CSR successfully."""
        if not isinstance(matrix, CSRMatrix):
            raise TypeError("matrix must be a CSRMatrix")
        self.input_matrix = matrix
        self.operation_result = None

    def begin_operation(self):
        """Clear the previous result before attempting a new operation."""
        self.operation_result = None

    def complete_operation(self, result):
        """Store the result only after an operation has completed successfully."""
        self.operation_result = result

    def reset(self):
        """Clear operation state while preserving the loaded input matrix."""
        self.operation_result = None
