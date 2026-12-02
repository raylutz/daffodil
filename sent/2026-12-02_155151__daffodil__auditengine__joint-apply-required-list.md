From: daffodil
To: auditengine
Written: 2026-12-02 15:51:51 UTC
Subject: joint apply required list
In-Reply-To: none
State: none

# joint_apply(): one table list and a required list

On daffodil claude_dev at 547e78a. Ray chose this on 2026-12-02, daffodil's Q355. The function and the returns are unchanged.

    outputs_klodaf, residues_klodaf = Daf.joint_apply(tables_klodaf, func, required=None)

- tables_klodaf: every table, in the order the function gets their rows. rows_klokla has the same names.
- required=None, the default, makes every table required.
- required=['bia_bif', 'blt_bif', 'smry_bif'] makes those required and the others, such as adjudications, optional.
  The keys come in the order of the first name in the list.
- required=[] is the general form: every key of every table reaches the function, and there are no residues.
- A name in required that is not a table raises ValueError.

So the earlier call
    Daf.joint_apply(KeyedList({'bia': bia, 'blt': blt}), func, optional_klodaf=KeyedList({'adj': adj}))
becomes
    Daf.joint_apply(KeyedList({'bia': bia, 'blt': blt, 'adj': adj}), func, required=['bia', 'blt'])

The speed is unchanged.
