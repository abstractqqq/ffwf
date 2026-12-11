import polars as pl
import polars.testing as pl_testing
import pytest

import ffwf as fw
from ffwf.polars import FwfSource


@pytest.fixture
def fwf_source(tmp_path):
    path = tmp_path / "rows.fwf"
    path.write_bytes(b"".join(f"{i:03d}value{i:02d}\n".encode() for i in range(20)))
    specs = [fw.FieldSpec("id", 0, 3, "i32"), fw.FieldSpec("value", 3, 7, "str")]
    return str(path), specs


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("chunk_size", [2, 20])
@pytest.mark.parametrize("limit_first", [True, False])
def test_limit_and_filter_order(fwf_source, engine, chunk_size, limit_first):
    path, specs = fwf_source
    lazy = fw.scan_fwf_pl(path, specs, chunk_size=chunk_size)
    eager = fw.read_fwf_pl(path, specs)
    predicate = pl.col("id") % 2 == 1
    if limit_first:
        query = lazy.head(5).filter(predicate)
        expected = eager.head(5).filter(predicate)
    else:
        query = lazy.filter(predicate).head(5)
        expected = eager.filter(predicate).head(5)
    # The filter column is absent from the final projection.
    pl_testing.assert_frame_equal(
        query.select("value").collect(engine=engine), expected.select("value")
    )


def test_source_limits_input_rows_before_filtering(fwf_source):
    path, specs = fwf_source
    source = FwfSource(path, specs, line_length=11, chunk_size=2, parallel=False)
    batches = list(source(["value"], pl.col("id") % 2 == 1, 5, None))
    assert pl.concat(batches)["value"].to_list() == ["value01", "value03"]


@pytest.mark.parametrize("chunk_size,hint,expected", [(None, 3, 3), (2, 3, 2)])
def test_source_batch_size_hint(fwf_source, chunk_size, hint, expected):
    path, specs = fwf_source
    source = FwfSource(path, specs, line_length=11, chunk_size=chunk_size, parallel=False)
    batches = list(source(None, None, None, hint))
    assert [row for batch in batches for row in batch["id"]] == list(range(20))
    assert max(batch.height for batch in batches) == expected
