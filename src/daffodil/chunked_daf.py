# chunked_daf.py
# copyright (c) 2026 Ray Lutz

"""
A large CSV table read one chunk at a time, through its chunk manifest.

The class keeps the CSV and its manifest together, so a caller asks about the table
and never handles the manifest.
"""

import os
from pathlib import Path
from typing import Any, Iterator, List

from daffodil.daf import Daf
from daffodil.daf_convert import CHUNK_MANIFEST_SUFFIX, _chunks_etag_of
from daffodil.lib.daf_types import T_ls


class ChunkedDaf:
    r"""
    A large CSV table, read one chunk at a time as a Daf.

    A ChunkedDaf is a CSV file written in chunks, with its chunk manifest beside it. It answers
    questions about the whole table from the manifest and the header line, and reads only the
    chunk asked for. Use it where each task takes one part of a table too large to read whole,
    as Lambda tasks over a table on S3 do. A variable that holds one is named with the suffix
    cdaf, as `bif_cdaf`.

    - `cdaf[i]` reads chunk i, as a Daf in memory. Every cell is text, as from `from_csv()`.
    - `num_chunks()` gives the number of chunks.
    - `num_rows()` gives the number of records in the whole table, from the manifest.
    - It has no `len()`, since that could mean either. `for chunk_daf in cdaf` reads the chunks in turn.
    - `columns()` and `num_cols()` describe each chunk's columns, from the CSV's header line.

    It is read-only. A chunk read is a new Daf, so a change to it does not reach the file.

    The manifest has one row per chunk, in chunk order, so chunk i is its row i, with no lookup.
    It gives each chunk's byte range in the CSV, its record count, and other facts. See
    `to_csv_chunks()` for its columns. It never holds the header line. The header is read from
    the CSV itself, once, so the columns always match the file.

    Make one with `from_daf()` or `from_csv_files()`, or open one that was written before by its
    path. For a CSV on S3, pass a seekable file object, as smart_open gives, and the manifest.

    Args:
        source: The CSV: a path, or a readable, seekable binary file object.
        manifest: The chunk manifest, as a Daf or a path. If None, it is read from beside a path source.

    Raises:
        ValueError: `source` is a file object and no manifest is given.

    Examples:
        Write a table of orders in chunks of 2 records. The CSV and its manifest are saved as files:

        >>> import os, tempfile
        >>> orders = Daf(cols=['id', 'item', 'amount'],
        ...              lol=[['o1', 'pen', 34], ['o2', 'ink', 52], ['o3', 'pad', 27], ['o4', 'cap', 61], ['o5', 'tag', 45]])
        >>> orders_path = os.path.join(tempfile.mkdtemp(), 'orders.csv')
        >>> orders_cdaf = ChunkedDaf.from_daf(orders, orders_path, chunk_rows=2)
        >>> orders_cdaf
        %% cdaf chunks=3; rows=5; cols=3; source='orders.csv'

        Ask about the whole table. Only the manifest and the header line are read:

        >>> orders_cdaf.num_chunks(), orders_cdaf.num_rows(), orders_cdaf.num_cols()
        (3, 5, 3)
        >>> orders_cdaf.columns()
        ['id', 'item', 'amount']

        Read chunk 1 alone, as a Daf:

        >>> orders_cdaf[1]
        <BLANKLINE>
        | id | item | amount |
        | -: | ---: | -----: |
        | o3 |  pad |     27 |
        | o4 |  cap |     61 |
        <BLANKLINE>
        %% daf rows=2; cols=3; keyfield=''; name=''
        <BLANKLINE>

        Open it again later by the CSV's path. The manifest is found beside it:

        >>> ChunkedDaf(orders_path)[-1]
        <BLANKLINE>
        | id | item | amount |
        | -: | ---: | -----: |
        | o5 |  tag |     45 |
        <BLANKLINE>
        %% daf rows=1; cols=3; keyfield=''; name=''
        <BLANKLINE>
    """

    def __init__(
            self,
            source:     Any,                    # a path, or a readable, seekable binary file object.
            manifest:   Any = None,             # the chunk manifest, as a Daf or a path.
            ) -> None:
        if manifest is None:
            if not isinstance(source, (str, Path)):
                raise ValueError("ChunkedDaf(): give the manifest when the source is a file object.")
            manifest = str(source) + CHUNK_MANIFEST_SUFFIX
        self.source: Any = source
        self.manifest_daf: Daf = manifest if isinstance(manifest, Daf) else Daf.from_csv(str(manifest))
        self._header_b: bytes | None = None

    # ---- Making one

    @classmethod
    def from_daf(
            cls,
            daf:        Daf,                    # the table to write.
            path:       str,                    # where to write the CSV. A name ending in .gz writes gzip.
            chunk_rows: int = 0,                # the records in each chunk.
            chunk_idx:  str = '',               # in place of chunk_rows, a column of chunk indexes.
            chunk_key:  str = '',               # a column whose first and last value each chunk records.
            ) -> 'ChunkedDaf':
        """
        Write a Daf as a CSV in chunks, with its manifest beside it, and open it.

        This is `to_csv_file()` with `chunk_rows` or `chunk_idx`. See `to_csv_chunks()` for how
        the chunks are set.

        Args:
            daf: The table to write.
            path: Where to write the CSV. A name ending in `.gz` writes gzip, one member per chunk.
            chunk_rows: The records in each chunk. The last chunk may hold fewer.
            chunk_idx: In place of `chunk_rows`, a column of chunk indexes, in order from 0.
            chunk_key: A column whose first and last value in each chunk the manifest records.

        Returns:
            The table, open for reading.

        Examples:
            Write a table of orders with one chunk for each delivery route. Route 1 has no orders, so
            its chunk is empty, and route 2 is still chunk 2:

            >>> import os, tempfile
            >>> orders = Daf(cols=['id', 'route', 'amount'], lol=[['o1', 0, 34], ['o2', 0, 52], ['o3', 2, 27]])
            >>> routes_cdaf = ChunkedDaf.from_daf(orders, os.path.join(tempfile.mkdtemp(), 'routes.csv'), chunk_idx='route')
            >>> routes_cdaf.num_chunks(), len(routes_cdaf[1]), len(routes_cdaf[2])
            (3, 0, 1)
        """
        daf.to_csv_file(path, chunk_rows=chunk_rows, chunk_idx=chunk_idx, chunk_key=chunk_key)
        return cls(path)

    @classmethod
    def from_csv_files(
            cls,
            sources:    Any,                    # paths, readable binary file objects or bytes, in chunk order.
            path:       str,                    # where to write the joined CSV. A name ending in .gz writes gzip.
            chunk_key:  str = '',               # a column whose first and last value each chunk records.
            src_etags:  T_ls | None = None,     # the etags of the sources, from the listing that found them.
            ) -> 'ChunkedDaf':
        """
        Join CSV files into one, each file a chunk, with its manifest beside it, and open it.

        Use it to combine the result files of many tasks. The files must have the same header.
        This is `concat_csv_files()`, writing to a file. With `src_etags`, `is_current()` can later
        tell whether the joined file still matches the sources.

        Args:
            sources: The files, in chunk order: paths, readable binary file objects, or bytes.
            path: Where to write the joined CSV. A name ending in `.gz` writes gzip.
            chunk_key: A column whose first and last value in each chunk the manifest records.
            src_etags: The etags of the sources, in the same order.

        Returns:
            The joined table, open for reading.

        Examples:
            Join the result files of two tasks, with their etags:

            >>> import os, tempfile
            >>> parts = [b'id,amount\\r\\no1,34\\r\\no2,52\\r\\n', b'id,amount\\r\\no3,27\\r\\n']
            >>> joined_path = os.path.join(tempfile.mkdtemp(), 'joined.csv')
            >>> joined_cdaf = ChunkedDaf.from_csv_files(parts, joined_path, src_etags=['e0', 'e1'])
            >>> joined_cdaf[1]
            <BLANKLINE>
            | id | amount |
            | -: | -----: |
            | o3 |     27 |
            <BLANKLINE>
            %% daf rows=1; cols=2; keyfield=''; name=''
            <BLANKLINE>

            Check later whether the joined file still matches the sources, by a fresh listing's etags:

            >>> joined_cdaf.is_current(['e0', 'e1']), joined_cdaf.is_current(['e0', 'e9'])
            (True, False)
        """
        with open(path, 'wb') as dest:
            manifest_daf: Daf = Daf.concat_csv_files(sources, dest, chunk_key=chunk_key, src_etags=src_etags,
                                                     gz=path.endswith('.gz'))
        manifest_daf.to_csv_file(path + CHUNK_MANIFEST_SUFFIX)
        return cls(path, manifest_daf)

    # ---- Size and columns

    def num_chunks(self) -> int:
        """
        Return the number of chunks.

        A ChunkedDaf has no `len()`, since it could mean chunks or records.
        Use this for the chunks, and `num_rows()` for the records.

        Returns:
            The number of chunks, counting any empty ones.
        """
        return len(self.manifest_daf)

    def num_rows(self) -> int:
        """
        Return the number of records in the whole table.

        It is the sum of the manifest's record counts. The CSV is not read.

        Returns:
            The number of records.
        """
        return sum(int(rows) for rows in self.manifest_daf.col('rows'))

    def columns(self) -> T_ls:
        """
        Return the column names of each chunk, from the CSV's header line.

        The header is read once, and kept.

        Returns:
            The column names.
        """
        return Daf.from_csv_buff(self._header()).columns()

    def num_cols(self) -> int:
        """
        Return the number of columns of each chunk, from the CSV's header line.

        Returns:
            The number of columns.
        """
        return len(self.columns())

    # ---- Reading

    def __getitem__(self, ichunk: int) -> Daf:
        """
        Read one chunk, by its position, as a Daf in memory.

        Only the chunk's bytes are read. A negative position counts from the end.

        Args:
            ichunk: The chunk to read.

        Returns:
            The chunk's records. Every cell is text.

        Raises:
            IndexError: There is no such chunk.
        """
        start: int = int(self.manifest_daf[ichunk, 'start'].to_value())
        length: int = int(self.manifest_daf[ichunk, 'length'].to_value())
        return Daf.from_csv_buff(self._header() + self._read(start, length))

    def __iter__(self) -> Iterator[Daf]:
        """
        Read the chunks in turn, each as a Daf, so memory holds one chunk at a time.

        Returns:
            An iterator over the chunks.
        """
        ichunk: int
        for ichunk in range(self.num_chunks()):
            yield self[ichunk]

    def to_daf(self) -> Daf:
        """
        Read the whole table into one Daf.

        Use it only for a table that fits in memory.

        Returns:
            Every record, in chunk order. Every cell is text.
        """
        lol: List[Any] = []
        chunk_daf: Daf
        for chunk_daf in self:
            lol += chunk_daf.lol
        return Daf(cols=self.columns(), lol=lol)

    # ---- Staleness

    def is_current(self, src_etags: T_ls) -> bool:
        """
        Tell whether the CSV still matches its source files, by their etags.

        A fresh listing of the source files gives their etags with no reads. If their hash equals
        the one kept in the manifest, nothing has changed. A table written without etags is never
        current. See `chunks_etag_of()`.

        Args:
            src_etags: The etags of the source files, in chunk order.

        Returns:
            True if the CSV matches, otherwise False.
        """
        if 'chunks_etag' not in self.manifest_daf.columns() or not len(self.manifest_daf):
            return False
        return self.manifest_daf[0, 'chunks_etag'].to_value() == _chunks_etag_of(src_etags)

    def __repr__(self) -> str:
        """ A one-line summary: the chunks, the records, the columns and the source. """
        return f"%% cdaf chunks={self.num_chunks()}; rows={self.num_rows()}; cols={self.num_cols()}; source='{self._source_name()}'"

    # ---- Internal

    def _source_name(self) -> str:
        """ The source's path, or its type for a file object. """
        if isinstance(self.source, (str, Path)):
            return os.path.basename(str(self.source))
        return type(self.source).__name__

    def _header(self) -> bytes:
        """
        The CSV's header bytes, the bytes before chunk 0, read once and kept.

        A table with no chunks holds only its header, so the whole file is read.
        """
        if self._header_b is None:
            if len(self.manifest_daf):
                self._header_b = self._read(0, int(self.manifest_daf[0, 'start'].to_value()))
            else:
                self._header_b = self._read(0, -1)
        return self._header_b

    def _read(self, start: int, length: int) -> bytes:
        """ The bytes of the source from start, for length bytes. """
        if isinstance(self.source, (str, Path)):
            with open(self.source, 'rb') as source_f:
                source_f.seek(start)
                return source_f.read(length)
        self.source.seek(start)
        return self.source.read(length)
