"""Servicios de la capa 2: uno por unidad (UD6-UD9).

Cada servicio expone la misma forma que el orquestador espera (ver README,
seccion "Contrato de servicios"). Mientras una parte no entregue su modelo, el
servicio corre en modo ``stub``: devuelve valores de demostracion marcados con
``modo = "stub"`` para que el tablero se pueda desarrollar en paralelo. Los
valores de un stub NUNCA van a ablation_summary.csv ni al Manual.
"""
