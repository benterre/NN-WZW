# Parameter sharing

Table 7 uses the R3 regulator at L = 4096. The letters in the sharing law indicate whether the frequency, scalar phase and scalar amplitude pools are shared. The search uses 64 ordered pairs and the check uses 16 reserved pairs. Higher quadrature orders check the selected settings on the reserved bank.

```powershell
$s = '04-finite-width-presentations-and-regulator-design'
& $py "$s/parameter-sharing/sharing_study.py" smoke --output tmp/sharing-smoke --workers 1
& $py "$s/parameter-sharing/sharing_study.py" search --output tmp/table7 --regulators R3 --workers 3
& $py "$s/parameter-sharing/sharing_study.py" validate --output tmp/table7 --regulators R3 --workers 3
```

Compare the selected and validated entries at L = 4096 with `reference/table7.json`. The [sharing report](SHARING_CHOICES_RESULTS.md) defines the selection, validation and auxiliary error columns and gives the R1 and R2 controls. The smoke check rebuilds its independent TT comparison with the standard stress compiler.
