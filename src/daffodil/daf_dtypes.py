# daf_dtypes.py
# copyright (c) 2026 Ray Lutz
"""
Methods of Daf for types and conversion.

Each function here takes the Daf as its first argument, or the class for a classmethod.
It is assigned in the Daf class body under its Daf name, without the underscore.
The docs show it under that name.

Some functions use names defined in daf.py, such as Daf, when they run.
daf.py sets those names here, as listed in _NAMES_FROM_DAF, once they exist.
An import at the top would be circular, since daf.py imports this module.
"""

from __future__ import annotations

from daffodil.lib.daf_types import T_dtype_dict, T_ls
import daffodil.lib.daf_utils    as daf_utils

from typing import Dict, Any, Type, TYPE_CHECKING

if TYPE_CHECKING:       # for mypy. daf.py sets the names below when the program runs.
    from daffodil.daf import Daf


def _set_dtypes(self: 'Daf',
        default_type: Type = str,
        typ_to_cols_dict: Dict[Type, T_ls] | None = None,
        ) -> 'Daf':

    """
    Set the dtype of every column, from a default and a few exceptions.

    Use it when most columns have one type and a few differ. The result is stored
    in `dtypes`. This does not convert any data. Call `apply_dtypes()` for that.

    If most columns differ, assign a dict to `dtypes` yourself.

    Args:
        default_type: The type of every column that is not listed.
        typ_to_cols_dict: Maps a type to the names of the columns of that type.

    Returns:
        This Daf, which has been changed.

    Raises:
        NotImplementedError: The Daf has no column names.

    Examples:
        Create a small Daf of a person, loaded as text:

        >>> daf = Daf(cols=['age', 'visits', 'name'], lol=[['34', '7', 'Ana Lopez']])
        >>> daf
        <BLANKLINE>
        | age | visits |   name    |
        | --: | -----: | --------: |
        |  34 |      7 | Ana Lopez |
        <BLANKLINE>
        %% daf rows=1; cols=3; keyfield=''; name=''
        <BLANKLINE>

        Record str as the type of every column, and int for two of them. Nothing is converted:

        >>> daf.set_dtypes(str, {int: ['age', 'visits']}).dtypes
        {'age': <class 'int'>, 'visits': <class 'int'>, 'name': <class 'str'>}
    """

    """ set dtypes from default and dol where the key of the dict is the type,
            and the list is the column names of that type.
            Useful if most columns are the same type and there are only a few exceptions.

            Otherwise, simply set my_daf.dtypes = dtypes dict, and then
            apply_dtypes() when reading files.
            writing files will generally automatically flatten.

            This function does NOT apply the types.

            @@TODO May want to provide a simpler function that sets a type to a set of columns.
        """

    if not self.hd:
        raise NotImplementedError ("self.hd must be defined to use .set_dtypes()")

    dtypes: T_dtype_dict = {}

    col_to_typ_dict = daf_utils.invert_dol_to_dict(typ_to_cols_dict or {})

    for colname in self.hd:

        if colname in col_to_typ_dict:
            dtypes[colname] = col_to_typ_dict[colname]
        else:
            dtypes[colname] = default_type

    self.dtypes = dtypes

    return self


def _apply_dtypes(self: 'Daf', *,
        dtypes:         T_dtype_dict | None = None,
        cols:           str | T_ls | None = None,
        unflatten:      bool=True,
        from_str:       bool=True,
        default_type:   Type=str,
        silent_error:   bool=False,
        reconvert:      bool=False,
        ) -> 'Daf':
    r"""
    Convert the columns to their dtypes, in place.

    A CSV file is read as text, because that is the fastest way to load it. Call
    this method to turn the columns you need into numbers, lists and so on. It
    changes the cells where they are and does not make a new table.

    Three steps are separate in daffodil:

    | Step | What it does |
    |---|---|
    | set `dtypes`, or `set_dtypes()` | declares the types of the columns. Nothing is converted |
    | `apply_dtypes()` | tries to convert the cells |
    | `check_schema()` | finds the cells that do not fit their dtypes |

    Conversion is permissive. Text that is not a number stays as it is, and no error is
    raised. So a column with an `int` dtype can still hold some text after this call.

    ### Which columns are converted

    Converting costs time, about 0.04 s for each column of 200,000 rows, so convert only what the
    code works with as numbers or lists. If a reader is not sure it will use a column, leave it as text.

    - With `cols`, the columns named there are converted, as their dtypes and `from_str` say. Each
      named column must exist, or `KeyError` is raised. With `silent_error=True`, a named column that
      does not exist is left out instead.
    - Without `cols`, or with `cols=[]`, the columns that the dtypes name are converted, those the
      table has. A schema may name more columns than the table has, as one schema for several tables
      of different shapes. Those it lacks are left out, with no error.
    - A column of the table that the dtypes do not name, such as one that newer code added to the
      file, is never an error. It is left as it is.
    - With `from_str`, the default, a `str` column is not converted, since its cells are text already.
      So naming a text column in `cols` checks that it exists, and costs nothing more.
    - A column that is not converted is not dropped. It stays in the table as it is. Dropping columns
      costs far more than leaving them.

    A column already converted is not converted again. The Daf keeps the last known conversion state of
    each column in [`cur_dtypes`][daffodil.daf.Daf.cur_dtypes]: the type it was last converted to, or
    str for a column read from text. A column whose state is already the type wanted is skipped, so a
    cached table can be converted a few columns at a time, by each reader for its own columns, and a
    column one reader converted costs the next nothing. A column whose state is not known is converted.
    Adding rows or writing cells does not change the state. When new cells need converting, pass
    `reconvert=True`, or set `cur_dtypes` to None.

    So the default is lenient: a schema and a table may differ in their columns, either way, with no
    error. Converting is not checking. Readers allow differences, and writers comply with the schema.
    To check that a table's columns are those of its schema, before writing it or where a reader needs
    them all, call [`check_schema(cols_only=True)`][daffodil.lib.daf_schema._check_schema], which reads
    no cell. `check_schema()` with no argument also checks that each cell fits its dtype.

    `silent_error` matters only when `cols` names columns. It is for a reader that names a column only
    some versions of a file have. With it, a named column that does not exist is left out, and a named
    column with no dtype gets `default_type`, where each would raise. Without `cols` it changes nothing.

    A reader that uses part of a table selects its rows first, then converts only the columns it uses,
    as `apply_dtypes(cols=['qty'])` for a 200 column table where the code adds up one column. A selection
    of a Daf shares its rows with the table, so converting the selection converts those rows in the
    table too. A Daf from `SqlDaf.to_daf()` has rows of its own, and its columns hold their types
    already, so it needs no conversion.

    The `dtypes` argument is a dict that maps a column name to a type, or one type for all columns.
    Without `cols`, it replaces the `dtypes` of the Daf. With `cols`, it only supplies the types of
    those columns, and the other entries of the `dtypes` of the Daf stay as they are. If neither the
    argument nor the Daf has dtypes, nothing happens. With no columns defined, the names are taken
    from the dtypes.

    A column named in `cols` that has no dtype raises `ValueError`, unless `silent_error` is True.
    Then it gets `default_type`, which is `str`, and is not converted unless `from_str` is False.

    Types must be plain types such as `int`, `float`, `bool`, `str`, `list`,
    `dict`, `tuple` or `set`. Annotations such as `List[str]` do not work.

    By default, columns of type `str` are skipped. The cells are assumed to be text
    already. Pass `from_str=False` when they may hold other values. Then each cell
    is converted with `str()`, except a bool, which becomes `'0'` or `'1'`. Columns of type `list` or `dict` are read from
    their text. Pass `unflatten=False` to leave them as text. That text is read
    about eight times faster when pyjson5 is installed, as with
    `pip install daffodil[pyjson5]`.

    An empty cell, such as two commas next to each other in a CSV file, is NULL,
    which is the empty string. It stays NULL when its column is converted to `int` or
    `float`, so a number column can hold NULL. A `bool` column is the exception: an
    empty cell becomes 0 there.

    A `bool` column gets 0 or 1. The text `0`, `false`, `no`, `n`, `f` and `off` give 0,
    and `1`, `true`, `yes`, `y`, `t` and `on` give 1, in lower case, capitalized or upper
    case. Other text stays as it is. So `'False'` gives 0, where Python's own `bool('False')`
    is True. None gives 0, and any other value gives 0 or 1 by its truth. The sum methods, `sum()`, `sum_np()`
    and `Daf.sum_da()`, skip a NULL cell. Python's own `sum()` of such a column
    raises `TypeError`, so use the methods of the Daf.

    A cell that cannot be converted to an `int` or a `float` keeps its text, so a bad
    value is still there to be found, as with `list` and `dict`. No error is raised
    for text. Call `check_schema()` to find such cells. A later step, such as a sum or a sort, may raise one. A cell that is
    not text and not a number, such as a list in an `int` column, cannot be given to
    `int()`, and raises `TypeError`. The `dtypes` do not limit what a cell can hold,
    so leave such a column out of the conversion. Whole number text of any size is
    converted exactly. Text with a decimal point or an exponent is converted to an
    `int` by way of a float, which cuts the decimal part.

    This method does the common conversions and keeps them simple. For your own
    rules, convert the columns yourself and then say what the types are. Use
    `apply_to_col()` for one column, or `apply_in_place()` for several. Your
    function can raise, collect the bad values, or use any default. Then set
    `dtypes`. This does not convert anything. See the last example.

    Args:
        dtypes: Maps column names to types, or a single type for all columns.
        cols: The columns to convert, or one column name. None or [] for the columns the dtypes name.
        unflatten: If True, read list and dict columns from their text.
        from_str: If True, the cells are text, so `str` columns are not converted.
        default_type: The type to use for a column that has no dtype.
        silent_error: If True, a named column that does not exist is left out, and one with no dtype gets `default_type`.
        reconvert: If True, convert even the columns whose last known state is already the type wanted.

    Returns:
        This Daf, which has been changed.

    Raises:
        ValueError: A column named in `cols` has no dtype, and `silent_error` is False.
        KeyError: A name in `cols` is not a column of the Daf, and `silent_error` is False.
        TypeError: A cell in an `int` or `float` column is not text and not a number.

    Examples:
        Create a small Daf of a person, loaded as text:

        >>> daf = Daf(cols=['age', 'height_m', 'name'], lol=[['34', '1.68', 'Ana Lopez']])
        >>> daf
        <BLANKLINE>
        | age | height_m |   name    |
        | --: | -------: | --------: |
        |  34 |     1.68 | Ana Lopez |
        <BLANKLINE>
        %% daf rows=1; cols=3; keyfield=''; name=''
        <BLANKLINE>

        Convert each column to its type, in place:

        >>> daf.apply_dtypes(dtypes={'age': int, 'height_m': float, 'name': str})
        <BLANKLINE>
        | age | height_m |   name    |
        | --: | -------: | --------: |
        |  34 |     1.68 | Ana Lopez |
        <BLANKLINE>
        %% daf rows=1; cols=3; keyfield=''; name=''
        <BLANKLINE>

        An empty cell stays empty, and the sum methods skip it:

        >>> daf = Daf.from_csv_buff('qty,visits\n2,\n,7\n6,4\n')
        >>> daf
        <BLANKLINE>
        | qty | visits |
        | --: | -----: |
        |   2 |        |
        |     |      7 |
        |   6 |      4 |
        <BLANKLINE>
        %% daf rows=3; cols=2; keyfield=''; name=''
        <BLANKLINE>
        >>> daf.apply_dtypes(dtypes={'qty': int, 'visits': int})
        <BLANKLINE>
        | qty | visits |
        | --: | -----: |
        |   2 |        |
        |     |      7 |
        |   6 |      4 |
        <BLANKLINE>
        %% daf rows=3; cols=2; keyfield=''; name=''
        <BLANKLINE>
        >>> daf.sum()
        {'qty': 8, 'visits': 11}

        Convert only some columns with `cols`. The others stay text, and the
        `dtypes` of the Daf are not changed:

        >>> daf = Daf(cols=['age', 'height_m', 'visits'], lol=[['34', '1.68', '7']],
        ...         dtypes={'age': int, 'height_m': float, 'visits': int})
        >>> daf
        <BLANKLINE>
        | age | height_m | visits |
        | --: | -------: | -----: |
        |  34 |     1.68 |      7 |
        <BLANKLINE>
        %% daf rows=1; cols=3; keyfield=''; name=''
        <BLANKLINE>
        >>> daf.apply_dtypes(cols=['age'])
        <BLANKLINE>
        | age | height_m | visits |
        | --: | -------: | -----: |
        |  34 |     1.68 |      7 |
        <BLANKLINE>
        %% daf rows=1; cols=3; keyfield=''; name=''
        <BLANKLINE>
        >>> print(daf.to_md(show='quotes'))
        | age | height_m | visits |
        | --: | -------: | -----: |
        |  34 |   '1.68' |    '7' |
        <BLANKLINE>
        >>> daf.dtypes == {'age': int, 'height_m': float, 'visits': int}
        True
        >>> daf.apply_dtypes(cols=['visits'])
        <BLANKLINE>
        | age | height_m | visits |
        | --: | -------: | -----: |
        |  34 |     1.68 |      7 |
        <BLANKLINE>
        %% daf rows=1; cols=3; keyfield=''; name=''
        <BLANKLINE>
        >>> print(daf.to_md(show='quotes'))
        | age | height_m | visits |
        | --: | -------: | -----: |
        |  34 |   '1.68' |      7 |
        <BLANKLINE>

        A `bool` column, and text that does not convert:

        >>> b_daf = Daf(cols=['member', 'visits'], lol=[['', '7'], ['0', 'unknown'], ['True', '12'], ['maybe', '']])
        >>> b_daf
        <BLANKLINE>
        | member | visits  |
        | -----: | ------: |
        |        |       7 |
        |      0 | unknown |
        |   True |      12 |
        |  maybe |         |
        <BLANKLINE>
        %% daf rows=4; cols=2; keyfield=''; name=''
        <BLANKLINE>
        >>> b_daf.apply_dtypes(dtypes={'member': bool, 'visits': int})
        <BLANKLINE>
        | member | visits  |
        | -----: | ------: |
        |      0 |       7 |
        |      0 | unknown |
        |      1 |      12 |
        |  maybe |         |
        <BLANKLINE>
        %% daf rows=4; cols=2; keyfield=''; name=''
        <BLANKLINE>
        >>> print(b_daf.to_md(show='quotes'))
        | member  |  visits   |
        | ------: | --------: |
        |       0 |         7 |
        |       0 | 'unknown' |
        |       1 |        12 |
        | 'maybe' |        '' |
        <BLANKLINE>

        Your own conversion, here one that records the values that fail:

        >>> bad = []
        >>> def to_int(value):
        ...     try:
        ...         return int(value)
        ...     except ValueError:
        ...         bad.append(value)
        ...         return ''
        >>> daf = Daf(cols=['age'], lol=[['34'], ['unknown'], ['27']])
        >>> daf
        <BLANKLINE>
        |   age   |
        | ------: |
        |      34 |
        | unknown |
        |      27 |
        <BLANKLINE>
        %% daf rows=3; cols=1; keyfield=''; name=''
        <BLANKLINE>
        >>> daf.apply_to_col('age', to_int)
        <BLANKLINE>
        | age |
        | --: |
        |  34 |
        |     |
        |  27 |
        <BLANKLINE>
        %% daf rows=3; cols=1; keyfield=''; name=''
        <BLANKLINE>
        >>> daf.dtypes = {'age': int}
        >>> daf
        <BLANKLINE>
        | age |
        | --: |
        |  34 |
        |     |
        |  27 |
        <BLANKLINE>
        %% daf rows=3; cols=1; keyfield=''; name=''
        <BLANKLINE>
        >>> bad
        ['unknown']

        **The other options.** A list column stays text with `unflatten=False`:

        >>> tags = Daf(cols=['id', 'tags'], lol=[['a1', '[1, 2]']])
        >>> print(tags.apply_dtypes(dtypes={'id': str, 'tags': list}, unflatten=False).to_md(show=['dtypes', 'quotes']))
        | id: str | tags: list (str) |
        | ------: | ---------------: |
        |    'a1' |         '[1, 2]' |
        <BLANKLINE>

        A str column is skipped by default, since the cells are taken to be text. With `from_str=False`
        each cell is made text:

        >>> mixed = Daf(cols=['id', 'qty'], lol=[[1, '3']])
        >>> print(mixed.apply_dtypes(dtypes={'id': str, 'qty': int}, from_str=False).to_md(show=['dtypes', 'quotes']))
        | id: str | qty: int |
        | ------: | -------: |
        |     '1' |        3 |
        <BLANKLINE>

        A column the dtypes do not name is left as it is, with no error:

        >>> part = Daf(cols=['id', 'qty'], lol=[['a1', '3']])
        >>> print(part.apply_dtypes(dtypes={'qty': int}).to_md(show=['dtypes', 'quotes']))
        |  id  | qty: int |
        | ---: | -------: |
        | 'a1' |        3 |
        <BLANKLINE>

        A column named in `cols` with no dtype raises, unless `silent_error=True` gives it `default_type`.
        Here the id column gets str, and with `from_str=False` it is made text:

        >>> numbered = Daf(cols=['id', 'qty'], lol=[[1, '3']])
        >>> print(numbered.apply_dtypes(dtypes={'qty': int}, cols=['id', 'qty'], silent_error=True, default_type=str, from_str=False).to_md(show=['dtypes', 'quotes']))
        | id: str | qty: int |
        | ------: | -------: |
        |     '1' |        3 |
        <BLANKLINE>

        Read only part of a wide table. Its schema is older, and lacks two columns that newer code added:

        >>> bif = Daf.from_csv_buff('ballot_id,image_h,image_w,qr_x,batch_seq\nb1,2200,1700,12,3\nb2,2210,1700,,4\n', keyfield='ballot_id')
        >>> bif.dtypes = {'ballot_id': str, 'image_h': int, 'image_w': int}
        >>> bif
        <BLANKLINE>
        | ballot_id | image_h | image_w | qr_x | batch_seq |
        | --------: | ------: | ------: | ---: | --------: |
        |        b1 |    2200 |    1700 |   12 |         3 |
        |        b2 |    2210 |    1700 |      |         4 |
        <BLANKLINE>
        %% daf rows=2; cols=5; keyfield='ballot_id'; name=''
        <BLANKLINE>

        Without `cols`, the columns the schema names are converted, and the two new ones are left alone:

        >>> print(bif.copy('editable').apply_dtypes().to_md(show=['dtypes', 'quotes']))
        | ballot_id: str | image_h: int | image_w: int | qr_x | batch_seq |
        | -------------: | -----------: | -----------: | ---: | --------: |
        |           'b1' |         2200 |         1700 | '12' |       '3' |
        |           'b2' |         2210 |         1700 |   '' |       '4' |
        <BLANKLINE>

        A reader that uses only the height names it, with the text id it also needs. The id is checked
        and left as text, the height is converted, and the width is left as text:

        >>> print(bif.apply_dtypes(cols=['ballot_id', 'image_h']).to_md(show=['dtypes', 'quotes']))
        | ballot_id: str | image_h: int | image_w: int (str) | qr_x | batch_seq |
        | -------------: | -----------: | -----------------: | ---: | --------: |
        |           'b1' |         2200 |             '1700' | '12' |       '3' |
        |           'b2' |         2210 |             '1700' |   '' |       '4' |
        <BLANKLINE>

        A named column that does not exist raises:

        >>> bif.apply_dtypes(cols=['ballot_id', 'image_dpi'])
        Traceback (most recent call last):
        ...
        KeyError: "apply_dtypes(): cols names ['image_dpi'], which are not columns of this Daf. ..."

        To require every column of the schema, name them all. Here the schema's columns are all there:

        >>> print(bif.apply_dtypes(cols=list(bif.dtypes)).to_md(show=['dtypes', 'quotes']))
        | ballot_id: str | image_h: int | image_w: int | qr_x | batch_seq |
        | -------------: | -----------: | -----------: | ---: | --------: |
        |           'b1' |         2200 |         1700 | '12' |       '3' |
        |           'b2' |         2210 |         1700 |   '' |       '4' |
        <BLANKLINE>

        With `silent_error=True`, a named column that does not exist is left out:

        >>> print(bif.apply_dtypes(cols=['image_w', 'image_dpi'], silent_error=True).to_md(show=['dtypes', 'quotes']))
        | ballot_id: str | image_h: int | image_w: int | qr_x | batch_seq |
        | -------------: | -----------: | -----------: | ---: | --------: |
        |           'b1' |         2200 |         1700 | '12' |       '3' |
        |           'b2' |         2210 |         1700 |   '' |       '4' |
        <BLANKLINE>

        A column already converted is skipped. A cached table read from text records each column as str,
        and each conversion records its type:

        >>> cache = Daf.from_csv_buff('id,qty,price\na1,3,1.5\nb2,10,4.0\n')
        >>> cache.dtypes = {'id': str, 'qty': int, 'price': float}
        >>> cache.cur_dtypes
        {'id': <class 'str'>, 'qty': <class 'str'>, 'price': <class 'str'>}
        >>> cache.apply_dtypes(cols=['qty']).cur_dtypes
        {'id': <class 'str'>, 'qty': <class 'int'>, 'price': <class 'str'>}

        A second reader asking for qty and price converts only price:

        >>> cache.apply_dtypes(cols=['qty', 'price']).cur_dtypes
        {'id': <class 'str'>, 'qty': <class 'int'>, 'price': <class 'float'>}

        New rows added as text are not known to the record. Pass `reconvert=True` to convert them too:

        >>> print(cache.append(['c3', '7', '2.5']).apply_dtypes(cols=['qty']).to_md(show='quotes'))
        |  id  | qty | price |
        | ---: | --: | ----: |
        | 'a1' |   3 |   1.5 |
        | 'b2' |  10 |   4.0 |
        | 'c3' | '7' | '2.5' |
        <BLANKLINE>
        >>> print(cache.apply_dtypes(cols=['qty', 'price'], reconvert=True).to_md(show='quotes'))
        |  id  | qty | price |
        | ---: | --: | ----: |
        | 'a1' |   3 |   1.5 |
        | 'b2' |  10 |   4.0 |
        | 'c3' |   7 |   2.5 |
        <BLANKLINE>
    """

    """ convert columns of daf array to the datatypes specified in self.dtypes or in passed parameter.
                dtypes can be a dict where each column may have a different type, or it can be a single type.
                dtypes may provide desired new types for only some of the columns.
                types in dtypes must be origin types, like bool, str, int, float, list, dict, tuple, set,
                    and not type annotations such as List[str] etc.
            columns (self.hd) must be defined.
            unflatten: unflatten from pyon or json to list or dict types
            if from_str is True, (default) assumes that data starts as str, such as when read from csv
                If the csv is first read, data is all delivered as str.
                Columns specified as str type are not converted.

            Note, this converts types in place, and does not create a new array.

            if no dtypes is passed and self.dtypes is not defined, do nothing.

            Note: dtypes can be a SUPERSET of the columns. I.e. a single dtypes definition can be
                    used for a number of tables that differ only in which columns are included.
        """

    if cols is not None:
        return self._apply_dtypes_to_cols(cols, dtypes, unflatten, from_str, default_type, silent_error, reconvert)

    # No cols means the columns the dtypes name, as cols=[] does. Given dtypes replace those of the Daf.
    if dtypes:
        self.dtypes = dtypes

    if not self.dtypes:
        return self

    # this adopts the hd from dtypes if not already defined.
    if not self.hd and self.dtypes and isinstance(self.dtypes, dict):
        self._cols_to_hd(self.dtypes.keys())

    return self._apply_dtypes_to_cols([], None, unflatten, from_str, default_type, silent_error, reconvert)


def _apply_dtypes_to_cols(self: 'Daf',
        cols:           str | T_ls,
        dtypes:         T_dtype_dict | None,
        unflatten:      bool,
        from_str:       bool,
        default_type:   Type,
        silent_error:   bool,
        reconvert:      bool = False,
        ) -> 'Daf':
    """
    Convert only the named columns, for `apply_dtypes()`. Internal use.

    The types come from `dtypes` if it is given, and otherwise from the `dtypes` of the Daf.
    A column that is not in `cols` is not converted and not checked, and its entry in the `dtypes` of the
    Daf is not changed. A given `dtypes` only updates the entries of the columns in `cols`.

    Args:
        cols: The columns to convert, or one column name.
        dtypes: Maps column names to types, or a single type for all the columns.
        unflatten: If True, read list and dict columns from their text.
        from_str: If True, the cells are text, so `str` columns are not converted.
        default_type: The type to use for a column that has no dtype.
        silent_error: If False, raise an error when a column to convert has no dtype.

    Returns:
        This Daf, which has been changed.

    Raises:
        KeyError: A name in `cols` is not a column of the Daf.
        ValueError: A column to convert has no dtype and `silent_error` is False.
    """
    cols_ls = [cols] if isinstance(cols, str) else list(cols)
    source = dtypes if dtypes else self.dtypes

    # An empty list names the columns of the dtypes, as a schema gives them. A schema may name more
    # columns than this table has, so those it lacks are left out, with no error.
    if not cols_ls:
        if not source:
            return self
        cols_ls = [col for col in source if col in self.hd] if isinstance(source, dict) else list(self.hd)

    # A named column that does not exist raises, unless silent_error, which leaves it out.
    missing_cols = [col for col in cols_ls if col not in self.hd]
    if missing_cols:
        if not silent_error:
            raise KeyError(f"apply_dtypes(): cols names {missing_cols}, which are not columns of this Daf. "
                           f"The columns are {list(self.hd)}.")
        cols_ls = [col for col in cols_ls if col in self.hd]

    if not source:
        return self                                         # no dtypes at all, so nothing to convert to.

    type_of_col: Dict[str, Any] = {}
    for col in cols_ls:
        if isinstance(source, dict):
            if col in source:
                type_of_col[col] = source[col]
            elif silent_error:
                type_of_col[col] = default_type
            else:
                raise ValueError(f"apply_dtypes(): no dtype for the columns to convert: "
                                 f"{[c for c in cols_ls if c not in source]}. "
                                 f"Add them to dtypes, or pass silent_error=True to use default_type.")
        else:
            type_of_col[col] = source                       # one type for all columns.

    if dtypes or any(not isinstance(self.dtypes, dict) or col not in self.dtypes for col in cols_ls):
        merged_dtypes = dict(self.dtypes) if isinstance(self.dtypes, dict) else {}
        merged_dtypes.update(type_of_col)
        self.dtypes = merged_dtypes

    if not self.lol or not self.lol[0]:
        return self

    # ---- Convert each column, unless its last known state is already the type wanted.
    # A column with no known state, or with reconvert, is converted. Its new state is recorded.
    known_d: Dict[str, Any] = {} if reconvert or self.cur_dtypes is None else self.cur_dtypes
    new_cur_d: Dict[str, Any] = dict(self.cur_dtypes) if self.cur_dtypes is not None else {}
    for col, desired_type in type_of_col.items():
        known_type: Any = known_d.get(col)
        if known_type is desired_type:
            continue
        if desired_type in [list, dict] and not unflatten:
            continue                                # left as its text.
        if desired_type is str and from_str and known_type is None:
            continue                                # taken to be text already, but not known, so not recorded.

        icol = self.hd[col]
        convert = daf_utils.get_converter(desired_type)     # look up the conversion once for the column.
        for row_la in self.lol:
            row_la[icol] = convert(row_la[icol])
        self._invalidate_kd_if_key([icol])          # a key such as '1' may now be 1.
        new_cur_d[col] = desired_type

    self.cur_dtypes = new_cur_d
    return self


def _flatten(self: 'Daf', convert_bool_to_int: bool=True, use_pyon: bool = True) -> 'Daf':
    """
    Turn list and dict cells into text, in place.

    You rarely need this. `to_csv_buff()` and `to_csv_file()` write every cell as
    text already, so a separate pass is not needed.

    Only the columns whose dtype is `list` or `dict` are changed. Each cell
    becomes its [PYON](../../guide/types.md#pyon) text. A column of dtype `bool` becomes 0 and 1. Without
    dtypes nothing happens.

    Leave `convert_bool_to_int` True. In daffodil a boolean is 0 or 1, never True or False. See
    [Booleans](../../guide/booleans.md).

    Args:
        convert_bool_to_int: If True, write bool columns as 0 and 1.
        use_pyon: Kept for compatibility. Only True is supported.

    Returns:
        This Daf, which has been changed.

    Raises:
        ValueError: `use_pyon` is False.
        RuntimeError: The Daf has rows and dtypes, but no column names.

    Examples:
        Create a small Daf with a list in one cell and a bool in another:

        >>> daf = Daf(cols=['scores', 'member'], lol=[[[88, 92], True]], dtypes={'scores': list, 'member': bool})
        >>> daf
        <BLANKLINE>
        |  scores  | member |
        | -------: | -----: |
        | [88, 92] |   True |
        <BLANKLINE>
        %% daf rows=1; cols=2; keyfield=''; name=''
        <BLANKLINE>

        Turn the list into its text, and the bool into 1:

        >>> daf.flatten()
        <BLANKLINE>
        |  scores  | member |
        | -------: | -----: |
        | [88, 92] |      1 |
        <BLANKLINE>
        %% daf rows=1; cols=2; keyfield=''; name=''
        <BLANKLINE>
    """
    if not use_pyon:
        raise ValueError("flatten(): use_pyon=False is not supported. Cells are flattened to PYON.")

    if not self.lol or not self.lol[0] or not self.dtypes:
        # this can sometimes happen, no worries.
        # when daf is constructed internally and has no list or dict types, there is no need to flatten.
        # in this case, the self.dtypes need not be initialized or used until the table is read.
        return self

    if not self.hd:     # pragma: no cover
        # should not be the case. Logic error.
        raise RuntimeError("flatten(): Daf has data and dtypes but no header")

    # first calculate all columns to consider
    cols = self.hd.keys()
    for col in cols:
        if isinstance(self.dtypes, dict):
            if col not in self.dtypes:
                continue
            desired_type = self.dtypes[col]
        else:
            desired_type = self.dtypes

        if desired_type in (list, dict):

            icol = self.hd[col]

            for irow in range(len(self.lol)):
                self.lol[irow][icol] = f"{self.lol[irow][icol]}"
            self._invalidate_kd_if_key([icol])

        if convert_bool_to_int and desired_type is bool:
            # this should be rare!

            icol = self.hd[col]

            for irow in range(len(self.lol)):

                self.lol[irow][icol] = int(bool(self.lol[irow][icol]))
            self._invalidate_kd_if_key([icol])

    return self


def _strip(self: 'Daf', chrs: str=' ') -> 'Daf':
    """
    Remove characters from both ends of every text cell, in place.

    Each character in `chrs` is removed on its own, so `'()"'` removes any mix of
    parentheses and quotes. Cells that are not text, and empty cells, are skipped.

    Args:
        chrs: The characters to remove.

    Returns:
        This Daf, which has been changed.

    Examples:
        Strip spaces, quotes and parentheses from each text cell. Numbers are left as they are:

        >>> Daf(cols=['name', 'age', 'city'], lol=[[' Ana Lopez ', 34, '("Denver")']]).strip(' ()"')
        <BLANKLINE>
        |   name    | age |  city  |
        | --------: | --: | -----: |
        | Ana Lopez |  34 | Denver |
        <BLANKLINE>
        %% daf rows=1; cols=3; keyfield=''; name=''
        <BLANKLINE>
    """
    """ remove leading or trailing characters in the string chrs from each str value in the array.
            modifies in-place.  Ignores non str values.

            each character in chrs treated seperately, such as strip('"()') removes quotes and parens.
        """

    for row_la in self.lol:
        for icol in range(len(row_la)):
            if isinstance(row_la[icol], str) and row_la[icol]:
                row_la[icol] = row_la[icol].strip(chrs)

    self._invalidate_kd()       # a key may have been stripped.

    return self
