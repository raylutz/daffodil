# test_daf_transform.py
#
# Tests for sorting, joining, and transforming operations: calc_cols, sort_by_colname,
# sort_by_colnames, split_where, remove_dups, apply_in_place, annotate_daf, update_by_keylist,
# replace_in_columns, join, join_records.
#
# This batch surfaced 4 real bugs, now fixed:
#   - calc_cols(include_cols='x') / calc_cols(exclude_cols='x') (string form) silently did
#     nothing -- the filter line was only reachable when include_cols/exclude_cols was a list.
#   - split_where(..., indirect_col=...) raised UnboundLocalError -- true_daf/false_daf were
#     only constructed in the non-indirect_col branch.
#   - replace_in_columns(cols=None, ...) raised TypeError (`self.keyfield in cols` where
#     cols was None); separately, the keyfield-invalidation check compared a column name
#     string against a list of column indices, which could never match.
#   - replace_in_columns() silently wrote the _MISSING sentinel object into the data when
#     `replacement` wasn't explicitly passed, since nothing ever checked for it. Now raises
#     ValueError instead.

import pytest

from daffodil.daf import Daf, KeysDisabledError
from daffodil.daf import Daf


# =====================================================================
# calc_cols
# =====================================================================

def test_calc_cols_no_filters_returns_all():
    daf = Daf(lol=[[1, 'a', True]], cols=['id', 'name', 'flag'])
    assert list(daf.calc_cols()) == ['id', 'name', 'flag']


def test_calc_cols_include_cols_string():
    daf = Daf(lol=[[1, 'a', True]], cols=['id', 'name', 'flag'])
    assert list(daf.calc_cols(include_cols='id')) == ['id']


def test_calc_cols_include_cols_list():
    daf = Daf(lol=[[1, 'a', True]], cols=['id', 'name', 'flag'])
    assert list(daf.calc_cols(include_cols=['id', 'flag'])) == ['id', 'flag']


def test_calc_cols_exclude_cols_string():
    daf = Daf(lol=[[1, 'a', True]], cols=['id', 'name', 'flag'])
    assert list(daf.calc_cols(exclude_cols='id')) == ['name', 'flag']


def test_calc_cols_exclude_cols_list():
    daf = Daf(lol=[[1, 'a', True]], cols=['id', 'name', 'flag'])
    assert list(daf.calc_cols(exclude_cols=['id', 'flag'])) == ['name']


def test_calc_cols_include_types_list():
    daf = Daf(lol=[[1, 'a', True]], cols=['id', 'name', 'flag'],
              dtypes={'id': int, 'name': str, 'flag': bool})
    assert list(daf.calc_cols(include_types=[int, bool])) == ['id', 'flag']


def test_calc_cols_include_types_single():
    daf = Daf(lol=[[1, 'a', True]], cols=['id', 'name', 'flag'],
              dtypes={'id': int, 'name': str, 'flag': bool})
    assert list(daf.calc_cols(include_types=int)) == ['id']


def test_calc_cols_exclude_types():
    daf = Daf(lol=[[1, 'a', True]], cols=['id', 'name', 'flag'],
              dtypes={'id': int, 'name': str, 'flag': bool})
    assert list(daf.calc_cols(exclude_types=[str])) == ['id', 'flag']


def test_calc_cols_no_cols_at_all_returns_empty():
    daf = Daf()
    assert daf.calc_cols() == []


def test_calc_cols_combined_include_and_exclude():
    daf = Daf(lol=[[1, 'a', True]], cols=['id', 'name', 'flag'])
    result = daf.calc_cols(include_cols=['id', 'name', 'flag'], exclude_cols=['name'])
    assert list(result) == ['id', 'flag']


# =====================================================================
# sort_by_colname / sort_by_colnames
# =====================================================================

def test_sort_by_colname_basic():
    daf = Daf(lol=[['10'], ['99'], ['8'], ['100'], ['0']], cols=['n'])
    daf.sort_by_colname('n')
    assert daf.lol == [['0'], ['10'], ['100'], ['8'], ['99']]


def test_sort_by_colname_length_priority():
    daf = Daf(lol=[['10'], ['99'], ['8'], ['100'], ['0']], cols=['n'])
    daf.sort_by_colname('n', length_priority=True)
    assert daf.lol == [['0'], ['8'], ['10'], ['99'], ['100']]


def test_sort_by_colname_reverse():
    daf = Daf(lol=[['10'], ['99'], ['8']], cols=['n'])
    daf.sort_by_colname('n', reverse=True)
    assert daf.lol == [['99'], ['8'], ['10']]


def test_sort_by_colname_empty_noop():
    daf = Daf()
    assert daf.sort_by_colname('n').lol == []


def test_sort_by_colname_single_row_noop():
    daf = Daf(lol=[[5]], cols=['n'])
    assert daf.sort_by_colname('n').lol == [[5]]


def test_sort_by_colnames_multi_column():
    daf = Daf(lol=[[1, 'b'], [1, 'a'], [0, 'z']], cols=['x', 'y'])
    daf.sort_by_colnames(['x', 'y'])
    assert daf.lol == [[0, 'z'], [1, 'a'], [1, 'b']]


# =====================================================================
# split_where
# =====================================================================

def test_split_where_basic():
    daf = Daf(lol=[[1], [10]], cols=['n'])
    true_daf, false_daf = daf.split_where(lambda row: row['n'] > 5)
    assert true_daf.lol == [[10]]
    assert false_daf.lol == [[1]]


def test_split_where_indirect_col():
    # this is the bug we found: previously raised UnboundLocalError
    daf = Daf(lol=[[1, {'x': 10}], [2, {'x': 1}]], cols=['id', 'meta'])
    true_daf, false_daf = daf.split_where(lambda row: row['x'] > 5, indirect_col='meta')
    assert true_daf.lol == [[1, {'x': 10}]]
    assert false_daf.lol == [[2, {'x': 1}]]


def test_split_where_preserves_keyfield_and_dtypes():
    daf = Daf(lol=[[1, 'a'], [2, 'b']], cols=['id', 'name'], keyfield='id', dtypes={'id': int, 'name': str})
    true_daf, false_daf = daf.split_where(lambda row: row['id'] > 1)
    assert true_daf.keyfield == 'id'
    assert true_daf.dtypes == {'id': int, 'name': str}


# =====================================================================
# remove_dups
# =====================================================================

def test_remove_dups_with_duplicates():
    daf = Daf(lol=[[1, 'a'], [2, 'b'], [1, 'c']], cols=['id', 'name'])
    unique_daf, dups_daf = daf.remove_dups('id')
    assert sorted(unique_daf.lol) == sorted([[1, 'c'], [2, 'b']])
    assert dups_daf.lol == [[1, 'a']]


def test_remove_dups_no_duplicates():
    daf = Daf(lol=[[1, 'a'], [2, 'b']], cols=['id', 'name'])
    unique_daf, dups_daf = daf.remove_dups('id')
    assert unique_daf.lol == [[1, 'a'], [2, 'b']]
    assert unique_daf is not daf
    assert unique_daf.lol[0] is daf.lol[0]
    assert dups_daf.lol == []


def _dups_daf(keyfield=''):
    return Daf(lol=[[1, 'a'], [2, 'b'], [1, 'c'], [3, 'd'], [2, 'e']], cols=['id', 'v'], keyfield=keyfield)


def test_remove_dups_default_uses_the_keyfield_of_the_daf():
    daf = _dups_daf('id')
    unique_daf, dups_daf = daf.remove_dups()
    assert unique_daf.lol == [[1, 'c'], [2, 'e'], [3, 'd']]
    assert dups_daf.lol == [[1, 'a'], [2, 'b']]
    assert unique_daf.keyfield == 'id'
    assert dups_daf.keyfield == 'id'


def test_remove_dups_does_not_change_the_daf():
    daf = _dups_daf('v')
    daf.remove_dups('id')
    assert daf.keyfield == 'v'
    assert daf.keys() == ['a', 'b', 'c', 'd', 'e']
    assert daf.num_rows() == 5
    daf2 = _dups_daf()
    daf2.remove_dups('id')
    assert daf2.keyfield == ''


def test_remove_dups_without_any_keyfield_raises():
    with pytest.raises(KeysDisabledError):
        _dups_daf().remove_dups()


def test_remove_dups_composite_keyfield():
    daf = Daf(lol=[[1, 'a', 0], [1, 'a', 1], [1, 'b', 2]], cols=['p', 'q', 'r'])
    unique_daf, dups_daf = daf.remove_dups(('p', 'q'))
    assert unique_daf.lol == [[1, 'a', 1], [1, 'b', 2]]
    assert dups_daf.lol == [[1, 'a', 0]]
    assert unique_daf.keyfield == ('p', 'q')


# =====================================================================
# apply_in_place
# =====================================================================

def test_apply_in_place_by_row():
    daf = Daf(lol=[[1, 'a'], [2, 'b']], cols=['id', 'name'])

    def upper_name(row):
        row['name'] = row['name'].upper()
        return row

    daf.apply_in_place(func=upper_name, by='row')
    assert daf.lol == [[1, 'A'], [2, 'B']]


def test_apply_in_place_by_row_with_rowkeys_filter():
    daf = Daf(lol=[[1, 'a'], [2, 'b'], [3, 'c']], cols=['id', 'name'], keyfield='id')

    def upper_name(row):
        row['name'] = row['name'].upper()
        return row

    daf.apply_in_place(func=upper_name, by='row', rowkeys=[1, 3])
    assert daf.lol == [[1, 'A'], [2, 'b'], [3, 'C']]


def test_apply_in_place_by_row_klist():
    daf = Daf(lol=[[1, 'a'], [2, 'b']], cols=['id', 'name'])

    def upper_klist(klist):
        klist['name'] = klist['name'].upper()

    daf.apply_in_place(func=upper_klist, by='row_klist')
    assert daf.lol == [[1, 'A'], [2, 'B']]


def test_apply_in_place_large_rowkeys_uses_dict_path():
    # exercises the len(rowkeys) >= 30 -> dict.fromkeys(rowkeys) branch
    daf = Daf(lol=[[i, 'x'] for i in range(40)], cols=['id', 'name'], keyfield='id')

    def upper_name(row):
        row['name'] = row['name'].upper()
        return row

    daf.apply_in_place(func=upper_name, by='row', rowkeys=list(range(35)))
    assert daf.lol[0] == [0, 'X']
    assert daf.lol[-1] == [39, 'x']


# =====================================================================
# annotate_daf
# =====================================================================

def test_annotate_daf_basic():
    daf = Daf(lol=[[1, ''], [2, '']], cols=['id', 'name'], keyfield='id')
    other = Daf(lol=[[1, 'Alice'], [2, 'Bob']], cols=['id', 'fullname'], keyfield='id')
    result = daf.annotate_daf(other, {'name': 'fullname'})
    assert result.lol == [[1, 'Alice'], [2, 'Bob']]


def test_annotate_daf_self_no_keyfield_raises():
    daf = Daf(lol=[[1, '']], cols=['id', 'name'])
    other = Daf(lol=[[1, 'Alice']], cols=['id', 'fullname'], keyfield='id')
    with pytest.raises(KeyError):
        daf.annotate_daf(other, {'name': 'fullname'})


def test_annotate_daf_other_no_keyfield_raises():
    daf = Daf(lol=[[1, '']], cols=['id', 'name'], keyfield='id')
    other = Daf(lol=[[1, 'Alice']], cols=['id', 'fullname'])
    with pytest.raises(KeyError):
        daf.annotate_daf(other, {'name': 'fullname'})


def test_annotate_daf_with_a_composite_keyfield():
    daf = Daf(lol=[[1, 'x', 'A'], [2, 'y', 'B']], cols=['id', 'k', 'v'], keyfield=['id', 'k'])
    other = Daf(lol=[[2, 'y', 'Q'], [1, 'x', 'P']], cols=['id', 'k', 'w'], keyfield=['id', 'k'])
    daf.annotate_daf(other, {'w2': 'w'})
    assert daf.lol == [[1, 'x', 'A', 'P'], [2, 'y', 'B', 'Q']]


# =====================================================================
# update_by_keylist
# =====================================================================

def test_update_by_keylist_basic():
    daf = Daf(lol=[[1, 'a', 10], [2, 'b', 20]], cols=['id', 'name', 'val'], keyfield='id')
    daf.update_by_keylist(keylist=[1], record={'val': 99})
    assert daf.lol == [[1, 'a', 99], [2, 'b', 20]]


def test_update_by_keylist_none_keylist_noop():
    daf = Daf(lol=[[1, 'a']], cols=['id', 'name'], keyfield='id')
    result = daf.update_by_keylist(keylist=None, record={'name': 'x'})
    assert result is daf
    assert daf.lol == [[1, 'a']]


def test_update_by_keylist_none_record_noop():
    daf = Daf(lol=[[1, 'a']], cols=['id', 'name'], keyfield='id')
    result = daf.update_by_keylist(keylist=[1], record=None)
    assert result is daf
    assert daf.lol == [[1, 'a']]


# =====================================================================
# replace_in_columns
# =====================================================================

def test_replace_in_columns_cols_none_processes_all():
    # this is the bug we found: previously raised TypeError when cols=None
    daf = Daf(lol=[[1, ''], [2, 'b']], cols=['id', 'name'], keyfield='id')
    result = daf.replace_in_columns(cols=None, find_values=[''], replacement='N/A')
    assert result.lol == [[1, 'N/A'], [2, 'b']]


def test_replace_in_columns_missing_replacement_raises():
    # this is the second bug we found: previously silently wrote the _MISSING sentinel
    daf = Daf(lol=[[1, '']], cols=['id', 'name'])
    with pytest.raises(ValueError):
        daf.replace_in_columns(cols=['name'], find_values=[''])


def test_replace_in_columns_find_values_none_is_noop():
    daf = Daf(lol=[[1, '']], cols=['id', 'name'])
    result = daf.replace_in_columns(cols=['name'], find_values=None)
    assert result.lol == [[1, '']]


def test_replace_in_columns_by_string_colname():
    daf = Daf(lol=[[1, ''], [2, 'b']], cols=['id', 'name'])
    result = daf.replace_in_columns(cols=['name'], find_values=[''], replacement='N/A')
    assert result.lol == [[1, 'N/A'], [2, 'b']]


def test_replace_in_columns_by_int_colidx():
    daf = Daf(lol=[[1, ''], [2, 'b']], cols=['id', 'name'])
    result = daf.replace_in_columns(cols=[1], find_values=[''], replacement='N/A')
    assert result.lol == [[1, 'N/A'], [2, 'b']]


def test_replace_in_columns_unknown_string_col_raises_keyerror():
    daf = Daf(lol=[[1, 'a']], cols=['id', 'name'])
    with pytest.raises(KeyError):
        daf.replace_in_columns(cols=['missing'], find_values=[''], replacement='x')


def test_replace_in_columns_invalid_col_type_raises_typeerror():
    daf = Daf(lol=[[1, 'a']], cols=['id', 'name'])
    with pytest.raises(TypeError):
        daf.replace_in_columns(cols=[1.5], find_values=[''], replacement='x')


def test_replace_in_columns_invalidates_kd_when_keyfield_touched():
    daf = Daf(lol=[[1, ''], [2, 'b']], cols=['id', 'name'], keyfield='id')
    daf._rebuild_kd_if_invalidated()
    daf.replace_in_columns(cols=['id'], find_values=[1], replacement=99)
    assert daf._kd == {}  # invalidated


def test_replace_in_columns_does_not_invalidate_kd_when_keyfield_untouched():
    daf = Daf(lol=[[1, ''], [2, 'b']], cols=['id', 'name'], keyfield='id')
    daf._rebuild_kd_if_invalidated()
    kd_before = dict(daf._kd)
    daf.replace_in_columns(cols=['name'], find_values=[''], replacement='N/A')
    assert daf._kd == kd_before


# =====================================================================
# join / join_records
# =====================================================================

def _make_join_dafs():
    left = Daf(lol=[[1, 'a'], [2, 'b'], [3, 'c']], cols=['id', 'name'], keyfield='id', name='left')
    right = Daf(lol=[[1, 100], [2, 200], [4, 400]], cols=['id', 'val'], keyfield='id', name='right')
    return left, right


def test_join_inner():
    left, right = _make_join_dafs()
    result = left.join(right, how='inner')
    assert result.lol == [[1, 'a', 100], [2, 'b', 200]]
    assert list(result.hd.keys()) == ['id', 'name', 'val']


def test_join_left():
    left, right = _make_join_dafs()
    result = left.join(right, how='left')
    assert result.lol == [[1, 'a', 100], [2, 'b', 200], [3, 'c', '']]


def test_join_right():
    left, right = _make_join_dafs()
    result = left.join(right, how='right')
    assert result.lol == [[1, 'a', 100], [2, 'b', 200], [4, '', 400]]


def test_join_outer():
    left, right = _make_join_dafs()
    result = left.join(right, how='outer')
    assert result.lol == [[1, 'a', 100], [2, 'b', 200], [3, 'c', ''], [4, '', 400]]


def test_join_invalid_how_raises():
    left, right = _make_join_dafs()
    with pytest.raises(ValueError):
        left.join(right, how='bogus')


def test_join_missing_keyfield_raises():
    left, right = _make_join_dafs()
    no_key = Daf(lol=[[1, 'a']], cols=['id', 'name'])
    with pytest.raises(KeysDisabledError):
        no_key.join(right)



def test_join_with_residue_gives_the_join_and_each_side_unmatched():
    """ The inner join, then each table's rows whose key the other lacks, in its own columns. """
    left, right = _make_join_dafs()
    joined, left_res, right_res = left.join_with_residue(right)
    assert joined.lol == left.join(right, how='inner').lol
    assert (left_res.columns(), left_res.lol) == (['id', 'name'], [[3, 'c']])
    assert (right_res.columns(), right_res.lol) == (['id', 'val'], [[4, 400]])
    assert left.lol == [[1, 'a'], [2, 'b'], [3, 'c']] and right.lol == [[1, 100], [2, 200], [4, 400]]


def test_join_with_residue_when_all_or_none_match():
    left, right = _make_join_dafs()
    joined, left_res, right_res = left.join_with_residue(left.copy('editable'))
    assert len(joined) == 3 and len(left_res) == 0 and len(right_res) == 0
    other = Daf(lol=[[7, 70]], cols=['id', 'val'], keyfield='id')
    joined, left_res, right_res = left.join_with_residue(other)
    assert len(joined) == 0 and left_res.lol == left.lol and right_res.lol == [[7, 70]]


def test_join_with_residue_passes_the_join_options():
    left = Daf(lol=[[1, 'a', 5], [2, 'b', 6]], cols=['id', 'name', 'val'], keyfield='id', name='left')
    right = Daf(lol=[[1, 100]], cols=['id', 'val'], keyfield='id', name='right')
    assert left.join_with_residue(right, shared_fields=['val'])[0].columns() == ['id', 'name', 'val']
    joined = left.join_with_residue(right, tag_other=True, name='both')[0]
    assert joined.columns() == left.join(right, tag_other=True).columns() and joined.name == 'both'


def test_join_with_residue_needs_keyfields():
    left, right = _make_join_dafs()
    with pytest.raises(KeysDisabledError):
        Daf(lol=[[1, 'a']], cols=['id', 'name']).join_with_residue(right)

def test_join_conflicting_column_default_suffixes():
    left = Daf(lol=[[1, 'a', 5]], cols=['id', 'name', 'val'], keyfield='id', name='left')
    right = Daf(lol=[[1, 100]], cols=['id', 'val'], keyfield='id', name='right')
    result = left.join(right, how='inner')
    assert result.lol == [[1, 'a', 5, 100]]
    assert list(result.hd.keys()) == ['id', 'name', 'val_left', 'val_right']


def test_join_shared_fields_avoids_suffixing():
    left = Daf(lol=[[1, 'a', 5]], cols=['id', 'name', 'val'], keyfield='id', name='left')
    right = Daf(lol=[[1, 100]], cols=['id', 'val'], keyfield='id', name='right')
    result = left.join(right, how='inner', shared_fields=['val'])
    assert result.lol == [[1, 'a', 5]]
    assert list(result.hd.keys()) == ['id', 'name', 'val']


def test_apply_in_place_by_row_writes_back_by_name():
    daf = Daf(lol=[['a', 1, 10], ['b', 2, 20]], cols=['g', 'x', 'y'])
    daf.apply_in_place(lambda row: {'y': row['y'], 'g': row['g'], 'x': row['x'] + 1})
    assert daf.lol == [['a', 2, 10], ['b', 3, 20]]


def test_apply_in_place_by_row_missing_key_keeps_value():
    daf = Daf(lol=[['a', 1, 10], ['b', 2, 20]], cols=['g', 'x', 'y'])
    daf.apply_in_place(lambda row: {'y': row['y'] + 1})
    assert daf.lol == [['a', 1, 11], ['b', 2, 21]]


def test_apply_in_place_by_row_extra_key_is_ignored():
    daf = Daf(lol=[['a', 1, 10]], cols=['g', 'x', 'y'])
    daf.apply_in_place(lambda row: {**row, 'new': 5})
    assert daf.lol == [['a', 1, 10]]
    assert daf.columns() == ['g', 'x', 'y']


def test_apply_in_place_by_row_changing_the_key_rebuilds_the_index():
    daf = Daf(lol=[['a', 1], ['b', 2]], cols=['g', 'x'], keyfield='g')
    daf.apply_in_place(lambda row: {**row, 'g': row['g'].upper()})
    assert daf.keys() == ['A', 'B']


def test_apply_in_place_by_row_with_keyedlist_itermode():
    daf = Daf(lol=[['a', 1], ['b', 2]], cols=['g', 'x'])
    daf.itermode = 'keyedlist'
    daf.apply_in_place(lambda row: {'x': row['x'] * 10})
    assert daf.lol == [['a', 10], ['b', 20]]


# narrow_to_wide

def _narrow(lol):
    return Daf(lol=lol, cols=['id', 'variable', 'value'])


def test_narrow_to_wide_grouped_by_id():
    result = _narrow([['x', 'a', 1], ['x', 'b', 2], ['y', 'a', 3], ['y', 'b', 4]]).narrow_to_wide(['id'])
    assert result.columns() == ['id', 'a', 'b']
    assert result.lol == [['x', 1, 2], ['y', 3, 4]]


def test_narrow_to_wide_rows_of_an_id_not_together():
    result = _narrow([['x', 'a', 1], ['y', 'a', 3], ['x', 'b', 2], ['y', 'b', 4]]).narrow_to_wide(['id'])
    assert result.columns() == ['id', 'a', 'b']
    assert result.lol == [['x', 1, 2], ['y', 3, 4]]


def test_narrow_to_wide_name_first_seen_in_a_later_id():
    result = _narrow([['x', 'a', 1], ['y', 'a', 3], ['y', 'c', 9]]).narrow_to_wide(['id'])
    assert result.columns() == ['id', 'a', 'c']
    assert result.lol == [['x', 1, ''], ['y', 3, 9]]


def test_narrow_to_wide_missing_combination_is_null():
    result = _narrow([['x', 'a', 1], ['x', 'b', 2], ['y', 'a', 3]]).narrow_to_wide(['id'])
    assert result.lol == [['x', 1, 2], ['y', 3, '']]


def test_narrow_to_wide_repeated_name_keeps_the_last_value():
    result = _narrow([['x', 'a', 1], ['x', 'a', 5]]).narrow_to_wide(['id'])
    assert result.lol == [['x', 5]]


def test_narrow_to_wide_wide_cols_chooses_and_orders():
    result = _narrow([['x', 'a', 1], ['x', 'b', 2], ['y', 'a', 3]]).narrow_to_wide(['id'], wide_cols=['b', 'a'])
    assert result.columns() == ['id', 'b', 'a']
    assert result.lol == [['x', 2, 1], ['y', '', 3]]


def test_narrow_to_wide_several_id_columns_and_custom_names():
    daf = Daf(lol=[['x', 1, 'a', 10], ['x', 2, 'a', 20], ['x', 1, 'b', 30]], cols=['p', 'q', 'k', 'v'])
    result = daf.narrow_to_wide(['p', 'q'], varname_col='k', value_col='v')
    assert result.columns() == ['p', 'q', 'a', 'b']
    assert result.lol == [['x', 1, 10, 30], ['x', 2, 20, '']]


def test_narrow_to_wide_empty():
    assert Daf().narrow_to_wide(['id']).shape() == (0, 0)


# ---- from test_daf_join_other_only_rows.py ----
# Rows found only in the other Daf of a right or outer join. Found 2026-10-14 while matching SqlDaf.join() to Daf.join().

def make_pair(other_key: str) -> tuple:
    a_daf: Daf = Daf(lol=[['k3', 'A3', 1], ['k1', 'A1', 2]], cols=['id', 'name', 'v'], keyfield='id')
    b_daf: Daf = Daf(lol=[['k3', 'B3', 7], ['k4', 'B4', 8]], cols=[other_key, 'name', 'w'], keyfield=other_key)
    return a_daf, b_daf


def test_outer_join_keeps_the_key_of_an_other_only_row_when_the_key_names_match():
    a_daf, b_daf = make_pair('id')
    assert a_daf.join(b_daf, how='outer').lol[-1] == ['k4', '', '', 'B4', 8]


def test_outer_join_keeps_the_key_of_an_other_only_row_when_the_key_names_differ():
    a_daf, b_daf = make_pair('ballot')
    assert a_daf.join(b_daf, how='outer').lol[-1][0] == 'k4'


def test_outer_join_keeps_a_shared_field_of_an_other_only_row():
    a_daf, b_daf = make_pair('id')
    assert a_daf.join(b_daf, how='outer', shared_fields=['name']).lol[-1] == ['k4', 'B4', '', 8]


@pytest.mark.parametrize('other_key', ['id', 'ballot'])
def test_right_join_takes_the_key_and_shared_fields_of_an_other_only_row(other_key):
    a_daf, b_daf = make_pair(other_key)
    assert a_daf.join(b_daf, how='right', shared_fields=['name']).lol == [['k3', 'A3', 1, 7], ['k4', 'B4', '', 8]]


def test_outer_join_with_tag_other_keeps_the_key_of_an_other_only_row():
    a_daf, b_daf = make_pair('ballot')
    joined_daf = a_daf.join(b_daf, how='outer', tag_other=True)
    assert joined_daf.columns() == ['id', 'name_daf1', 'v', 'name_daf2', 'w_daf2']
    assert joined_daf.lol[-1] == ['k4', '', '', 'B4', 8]


def test_inner_and_left_join_are_unchanged_by_other_only_rows():
    a_daf, b_daf = make_pair('id')
    assert a_daf.join(b_daf, how='inner', shared_fields=['name']).lol == [['k3', 'A3', 1, 7]]
    assert a_daf.join(b_daf, how='left', shared_fields=['name']).lol == [['k3', 'A3', 1, 7], ['k1', 'A1', 2, '']]


# ---- update_with_history ----
#
# A rerun of some records is merged into a table read from its CSV file, every cell text.
# A changed record takes the rerun's rows, and its prior rows go to history.
# A changed key with no prior rows gets a history row with only its key.

UWH_COLS = ['bid', 'opt', 'v']


def prior_marks() -> Daf:
    """ A table as read from its file. Record a has two rows. """
    return Daf(cols=UWH_COLS, lol=[['a', '1', '0'], ['a', '2', '1'], ['b', '1', '1'], ['c', '1', '0']])


def rerun_marks() -> Daf:
    """ A typed rerun of a, c and d. a differs, c is the same, d is new to the table. """
    return Daf(cols=UWH_COLS, lol=[['a', 1, 1], ['a', 2, 0], ['c', 1, 0], ['d', 1, 1]])


def test_update_with_history_walks_the_key_order():
    updated, history = prior_marks().update_with_history(rerun_marks(), by='bid', key_order=['a', 'b', 'd', 'c'])
    assert updated.lol == [['a', '1', '1'], ['a', '2', '0'], ['b', '1', '1'], ['d', '1', '1'], ['c', '1', '0']]
    assert history.lol == [['a', '1', '0'], ['a', '2', '1'], ['d', '', '']]


def test_update_with_history_without_a_key_order_keeps_the_prior_order_with_new_keys_last():
    updated, _history = prior_marks().update_with_history(rerun_marks(), by='bid')
    assert updated.col('bid') == ['a', 'a', 'b', 'c', 'd']


def test_update_with_history_key_order_may_be_a_daf_of_keys():
    tasks_daf = Daf(cols=['bid', 'file'], lol=[['d', 'x'], ['c', 'y'], ['b', 'z'], ['a', 'w']], keyfield='bid')
    updated, _history = prior_marks().update_with_history(rerun_marks(), by='bid', key_order=tasks_daf)
    assert updated.col('bid') == ['d', 'c', 'b', 'a', 'a']


def test_update_with_history_raises_for_a_key_of_either_table_not_in_key_order():
    with pytest.raises(ValueError, match='not in key_order'):
        prior_marks().update_with_history(rerun_marks(), by='bid', key_order=['a', 'b', 'c'])
    with pytest.raises(ValueError, match='not in key_order'):
        prior_marks().update_with_history(rerun_marks(), by='bid', key_order=['a', 'c', 'd'])


def test_update_with_history_key_in_key_order_but_in_neither_table_adds_nothing():
    rerun_daf = Daf(cols=UWH_COLS, lol=[['c', 1, 0]])
    updated, history = prior_marks().update_with_history(rerun_daf, by='bid', key_order=['a', 'x', 'b', 'c'])
    assert updated.lol == prior_marks().lol
    assert len(history) == 0


def test_update_with_history_record_with_fewer_rows_replaces_all_its_prior_rows():
    rerun_daf = Daf(cols=UWH_COLS, lol=[['a', 1, 1]])
    updated, history = prior_marks().update_with_history(rerun_daf, by='bid')
    assert updated.lol == [['a', '1', '1'], ['b', '1', '1'], ['c', '1', '0']]
    assert history.lol == [['a', '1', '0'], ['a', '2', '1']]


def test_update_with_history_keyed_rows_changed_unchanged_and_added():
    prior_daf = Daf(cols=['bid', 'v'], lol=[['a', '0'], ['b', '1'], ['c', '2']], keyfield='bid')
    rerun_daf = Daf(cols=['bid', 'v'], lol=[['b', 5], ['c', 2], ['e', 7]], keyfield='bid')
    updated, history = prior_daf.update_with_history(rerun_daf)
    assert updated.lol == [['a', '0'], ['b', '5'], ['c', '2'], ['e', '7']]
    assert history.lol == [['b', '1'], ['e', '']]
    assert updated.keyfield == 'bid' and history.keyfield == ''
    assert updated.select_record('b')['v'] == '5'


def test_update_with_history_typed_rerun_equal_to_the_text_is_no_change():
    cols = ['bid', 'n', 'f', 'cv', 'flag', 'e']
    prior_daf = Daf(cols=cols, lol=[['a', '3', '1.5', "{'c0': 1}", '1', '']])
    rerun_daf = Daf(cols=cols, lol=[['a', 3, 1.5, {'c0': 1}, 1, None]])
    updated, history = prior_daf.update_with_history(rerun_daf, by='bid')
    assert len(history) == 0
    assert updated.lol == prior_daf.lol


def test_update_with_history_rerun_with_no_rows_changes_nothing():
    for rerun_daf in (Daf(), Daf(cols=UWH_COLS), Daf(cols=['other'])):
        updated, history = prior_marks().update_with_history(rerun_daf, by='bid')
        assert updated.lol == prior_marks().lol and updated.columns() == UWH_COLS
        assert len(history) == 0 and history.columns() == UWH_COLS


def test_update_with_history_raises_for_other_columns():
    rerun_daf = Daf(cols=['bid', 'opt', 'v', 'g'], lol=[['a', 1, 1, 0]])
    with pytest.raises(ValueError, match="Only in the rerun: \\['g'\\]"):
        prior_marks().update_with_history(rerun_daf, by='bid')


def test_update_with_history_lines_up_the_same_columns_in_another_order():
    rerun_daf = Daf(cols=['v', 'bid', 'opt'], lol=[[1, 'b', 1]])
    updated, history = prior_marks().update_with_history(rerun_daf, by='bid')
    assert updated.columns() == UWH_COLS
    assert updated.lol == prior_marks().lol
    assert len(history) == 0


def test_update_with_history_changes_neither_input_and_shares_no_rows():
    prior_daf, rerun_daf = prior_marks(), rerun_marks()
    updated, history = prior_daf.update_with_history(rerun_daf, by='bid')
    assert prior_daf.lol == prior_marks().lol
    assert rerun_daf.lol == rerun_marks().lol
    updated[1, 'v'] = 'changed'
    history[0, 'v'] = 'changed'
    assert prior_daf.lol == prior_marks().lol


def test_update_with_history_raises_with_no_by_and_no_keyfield():
    with pytest.raises(ValueError, match='needs a by column'):
        prior_marks().update_with_history(rerun_marks())


# ---- joint_apply(): several tables combined by key, with residues

def _joint_tables_klodaf():
    from daffodil.keyedlist import KeyedList
    people = Daf(cols=['id', 'name', 'city'], keyfield='id', lol=[
        ['p1', 'Ana', 'Denver'], ['p2', 'Ben', 'Austin'], ['p3', 'Chen', 'Boston'], ['p4', 'Dana', 'Reno']])
    visits = Daf(cols=['id', 'city', 'visits'], keyfield='id', lol=[
        ['p4', 'Reno', 1], ['p2', 'Dallas', 7], ['p1', 'Denver', 4], ['p9', 'Reno', 2]])
    pay = Daf(cols=['id', 'salary'], keyfield='id', lol=[['p1', 52000], ['p2', 64000], ['p8', 41000]])
    notes = Daf(cols=['id', 'note'], keyfield='id', lol=[['p2', 'moved'], ['p7', 'new']])
    return KeyedList({'people': people, 'visits': visits, 'pay': pay, 'notes': notes}), ['people', 'visits', 'pay']


def _flag(key, rows_klokla):
    note = rows_klokla['notes'] if 'notes' in rows_klokla.keys() else None
    return {'full': {'id': key, 'differs': int(rows_klokla['people']['city'] != rows_klokla['visits']['city']),
                     'note': note['note'] if note is not None else ''}}


def test_joint_apply_combines_keys_every_required_table_has_in_the_first_tables_order():
    tables, required = _joint_tables_klodaf()
    outputs, residues = Daf.joint_apply(tables, _flag, required)
    assert outputs['full'].lol == [['p1', 0, ''], ['p2', 1, 'moved']]
    assert {name: residues[name].keys() for name in residues.keys()} == \
        {'people': ['p3', 'p4'], 'visits': ['p4', 'p9'], 'pay': ['p8'], 'notes': ['p7']}


def test_joint_apply_optional_table_never_drops_a_key_and_keeps_its_unmatched_rows():
    """ A note for p7, in no required table, reaches no function call, so it goes to the residue of notes. """
    tables, required = _joint_tables_klodaf()
    seen = []
    outputs, residues = Daf.joint_apply(tables, lambda key, rows: seen.append((key, rows['notes'] and rows['notes'].to_dict())), required)
    assert seen == [('p1', None), ('p2', {'id': 'p2', 'note': 'moved'})]
    assert len(outputs) == 0 and list(residues.keys()) == ['people', 'visits', 'pay', 'notes']
    assert residues['notes'].lol == [['p7', 'new']]


def test_joint_apply_residues_list_required_tables_in_their_order_then_optional_ones():
    tables, required = _joint_tables_klodaf()
    outputs, residues = Daf.joint_apply(tables, lambda key, rows: None, ['pay', 'people'])
    assert list(residues.keys()) == ['pay', 'people', 'visits', 'notes']
    assert residues['visits'].keys() == ['p4', 'p9'] and residues['notes'].keys() == ['p7']


def test_joint_apply_two_required_tables_match_join_with_residue():
    from daffodil.keyedlist import KeyedList
    tables, required = _joint_tables_klodaf()
    people, visits = tables['people'], tables['visits']
    outputs, residues = Daf.joint_apply(KeyedList({'people': people, 'visits': visits}),
                                        lambda key, rows: {'j': rows['people'].to_dict() | {'visits': rows['visits']['visits']}})
    _joined, left_res, right_res = people.join_with_residue(visits, shared_fields=['city'])
    assert residues['people'].lol == left_res.lol and residues['visits'].lol == right_res.lol
    assert outputs['j'].lol == [['p1', 'Ana', 'Denver', 4], ['p2', 'Ben', 'Austin', 7], ['p4', 'Dana', 'Reno', 1]]


def test_joint_apply_outputs_take_the_union_of_the_names_their_rows_use():
    from daffodil.keyedlist import KeyedList
    tables, required = _joint_tables_klodaf()
    outputs, _res = Daf.joint_apply(KeyedList({'people': tables['people']}),
                                    lambda key, rows: {'o': {'id': key, 'x': 1} if key == 'p1' else [{'id': key, 'y': 2}, None][:1]})
    assert outputs['o'].columns() == ['id', 'x', 'y']
    assert outputs['o'].lol[:2] == [['p1', 1, ''], ['p2', '', 2]]


def test_joint_apply_errors():
    from daffodil.keyedlist import KeyedList
    tables, required = _joint_tables_klodaf()
    with pytest.raises(ValueError, match='at least one table'):
        Daf.joint_apply(KeyedList({}), _flag)
    with pytest.raises(ValueError, match='keyfield'):
        Daf.joint_apply(KeyedList({'a': Daf(cols=['id'], lol=[['p1']])}), _flag)
    with pytest.raises(TypeError, match='must return'):
        Daf.joint_apply(tables, lambda key, rows: ['bad'], required)
    with pytest.raises(TypeError, match='not a dict'):
        Daf.joint_apply(tables, lambda key, rows: {'o': 'bad'}, required)


def test_joint_apply_rows_klokla_keeps_each_tables_own_columns_and_shares_its_rows():
    """ Each table's row keeps its own columns and is the table's own row list. None marks a missing optional row. """
    tables, required = _joint_tables_klodaf()
    got = {}
    Daf.joint_apply(tables, lambda key, rows: got.update({key: {name: row and row.to_dict() for name, row in rows.items()}}), required)
    assert got['p2'] == {'people': {'id': 'p2', 'name': 'Ben', 'city': 'Austin'}, 'visits': {'id': 'p2', 'city': 'Dallas', 'visits': 7},
                         'pay': {'id': 'p2', 'salary': 64000}, 'notes': {'id': 'p2', 'note': 'moved'}}
    assert got['p1']['notes'] is None


def test_joint_apply_rows_klokla_is_refilled_for_each_key_and_writes_reach_a_daf():
    """ The same KeyedLists come for every key. On a Daf, assigning to a row changes the table. """
    tables, required = _joint_tables_klodaf()
    kept = []

    def touch(key, rows):
        kept.append(rows)
        rows['pay']['salary'] = rows['pay']['salary'] + 1

    Daf.joint_apply(tables, touch, required)
    assert kept[0] is kept[1]
    assert tables['pay'].col('salary') == [52001, 64001, 41000]


def test_joint_apply_required_none_makes_every_table_required():
    """ With no required list, every table is required, so notes, which lacks most keys, keeps them out. """
    tables, _required = _joint_tables_klodaf()
    seen = []
    outputs, residues = Daf.joint_apply(tables, lambda key, rows: seen.append(key))
    assert seen == ['p2'] and list(residues.keys()) == ['people', 'visits', 'pay', 'notes']
    assert residues['notes'].keys() == ['p7']


def test_joint_apply_required_empty_gives_every_key_and_no_residues():
    """ With an empty required list, every key reaches the function, in the order of the first table it is in. """
    tables, _required = _joint_tables_klodaf()
    seen = []
    outputs, residues = Daf.joint_apply(tables, lambda key, rows: seen.append((key, [n for n, row in rows.items() if row is not None])), [])
    assert seen == [('p1', ['people', 'visits', 'pay']), ('p2', ['people', 'visits', 'pay', 'notes']), ('p3', ['people']),
                    ('p4', ['people', 'visits']), ('p9', ['visits']), ('p8', ['pay']), ('p7', ['notes'])]
    assert len(residues) == 0


def test_joint_apply_required_name_not_a_table_raises():
    tables, _required = _joint_tables_klodaf()
    with pytest.raises(ValueError, match='not tables'):
        Daf.joint_apply(tables, _flag, ['people', 'payroll'])

