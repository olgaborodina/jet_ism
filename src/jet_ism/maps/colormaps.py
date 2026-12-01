"""
Vendored colormap data.

CMasher's `eclipse` colormap, embedded so jet_ism does not take a dependency on
the cmasher package. Taken from

    https://github.com/1313e/CMasher
    src/cmasher/colormaps/eclipse/eclipse_hex.txt

CMasher is BSD 3-Clause licensed, Copyright (c) 2019-2021 Ellert van der Velden.
If you publish a figure using it, cite van der Velden (2020), JOSS 5(46), 2004.

`eclipse` is a sequential map running black -> blue -> green -> yellow. Its dark
end is very dark, which is a problem for the two-channel maps here: those use
the colormap for the field and the pixel brightness for the column density, so a
low-value pixel in low-density gas gets darkened twice and disappears. Use
`sub_colormap(..., start=...)` to drop the darkest part of the ramp.
"""

import numpy as np
from gaepsi2 import color

# 256-entry RGB lookup table, as hex, 8 per line
ECLIPSE_HEX = (
    "000000 000000 000000 000001 010101 010101 010102 020203 "

    "020203 030304 030305 040407 040508 050609 05060B 06070C "

    "07080E 08090F 080A11 090B12 0A0C14 0B0D15 0B0E17 0C0F18 "

    "0D101A 0D111C 0E121D 0F131F 0F1420 101522 111623 111725 "

    "121826 121928 131A29 131B2B 141C2D 141D2E 141E30 151F31 "

    "152033 152135 162236 162338 162439 16253B 16263C 16273E "

    "16283F 162941 162A43 162B44 162C46 162D47 162E49 152F4A "

    "15304B 14314D 14324E 133350 123451 113552 113753 103854 "

    "0F3956 0D3A57 0C3B57 0B3C58 0A3D59 093E5A 083F5B 07415B "

    "06425C 05435C 05445D 05455D 05465D 06475E 07485E 07495E "

    "094A5E 0A4B5F 0C4C5F 0D4D5F 0F4E5F 114F5F 13505F 155160 "

    "165260 185260 1A5360 1C5460 1E5560 1F5660 215761 235861 "

    "255961 265961 285A61 2A5B61 2C5C62 2D5D62 2F5E62 315E62 "

    "325F62 346063 356163 376263 396263 3A6363 3C6464 3D6564 "

    "3F6664 406664 426765 436865 456965 466A65 486A66 496B66 "

    "4B6C66 4C6D66 4E6E67 4F6E67 516F67 527068 547168 557268 "

    "567269 587369 597469 5B7569 5C766A 5D776A 5F776A 60786B "

    "62796B 637A6B 647B6B 667B6C 677C6C 697D6C 6A7E6C 6C7F6C "

    "6D7F6D 6E806D 70816D 71826D 73836D 74836E 76846E 77856E "

    "79866E 7A876E 7C876E 7D886E 7F896E 808A6E 828B6E 848B6E "

    "858C6E 878D6E 888E6E 8A8E6E 8C8F6E 8D906E 8F916E 91916E "

    "92926E 94936E 96946E 98946E 99956E 9B966E 9D976E 9F976E "

    "A0986E A2996D A4996D A69A6D A89B6D AA9C6D AB9C6D AD9D6D "

    "AF9E6C B19E6C B39F6C B5A06C B7A16C B8A16B BAA26B BCA36B "

    "BEA36A C0A46A C2A56A C4A569 C6A669 C8A769 C9A868 CBA868 "

    "CDA967 CFAA67 D1AB66 D3AB65 D4AC65 D6AD64 D8AE63 DAAF63 "

    "DBB062 DDB161 DEB260 E0B35F E1B45F E2B55E E3B65D E5B75D "

    "E6B85C E7B95B E8BB5B E9BC5A E9BD5A EABF59 EBC059 ECC159 "

    "EDC358 EDC458 EEC658 EFC758 EFC857 F0CA57 F1CB57 F1CD57 "

    "F2CE57 F3D057 F3D157 F4D356 F4D456 F5D656 F5D756 F6D956 "

    "F7DA56 F7DC56 F8DD56 F8DF56 F9E156 F9E256 FAE456 FAE556 "

    "FBE755 FBE955 FCEA55 FCEC55 FCED55 FDEF55 FDF155 FEF255 "

).split()


# CMasher's `ember`, same source and licence as ECLIPSE above. Black -> red ->
# orange -> yellow, monotonic in lightness, which is what an overlay on a pale
# density background needs: `rainbow` (the old sfrmap) dips in lightness through
# its green/cyan midrange, so mid-level star formation sank into the background.
EMBER_HEX = (
    "000000 000000 000000 000001 010101 010101 010102 010203 "
    "020204 020305 030306 030407 040408 05050A 06050B 06060D "
    "07070E 090710 0A0811 0B0913 0D0914 0E0A16 0F0B17 110B18 "
    "120C1A 130D1B 150D1C 160E1D 180E1F 190F20 1B1021 1C1022 "
    "1E1123 1F1124 211225 221226 241328 251329 27132A 28142B "
    "2A142C 2B152C 2D152D 2E152E 30162F 311630 331631 341732 "
    "361733 371734 391834 3B1835 3C1836 3E1837 3F1937 411938 "
    "431939 44193A 46193A 47193B 491A3B 4B1A3C 4C1A3D 4E1A3D "
    "501A3E 511A3E 531A3F 551A3F 561A40 581A40 5A1A41 5B1A41 "
    "5D1A42 5F1A42 601A42 621A43 641A43 651A43 671A44 691A44 "
    "6A1A44 6C1945 6E1945 701945 711945 731945 751845 761846 "
    "781846 7A1846 7C1746 7D1746 7F1746 811646 821646 841546 "
    "861545 881545 891445 8B1445 8D1345 8F1345 901244 921244 "
    "941144 951043 971043 990F43 9B0F42 9C0E42 9E0D41 A00D41 "
    "A10C40 A30C40 A50B3F A60B3F A80A3E AA0A3D AB0A3D AD0A3C "
    "AE093B B0093A B10A3A B30A39 B50A38 B60B37 B70C36 B90C35 "
    "BA0D34 BC0E33 BD1033 BF1132 C01231 C11430 C2152F C4172E "
    "C5182D C61A2C C71B2B C81D2A CA1F29 CB2128 CC2227 CD2426 "
    "CE2625 CF2824 D02923 D12B22 D22D21 D32F20 D3301F D4321F "
    "D5341E D6361D D7381C D8391B D83B1A D93D19 DA3F18 DB4018 "
    "DB4217 DC4416 DD4615 DD4714 DE4913 DF4B12 DF4C12 E04E11 "
    "E15010 E1510F E2530E E2550D E3570C E4580C E45A0B E55C0A "
    "E55D09 E65F08 E66107 E76207 E76406 E86605 E86705 E96904 "
    "E96B04 EA6C03 EA6E03 EA6F02 EB7102 EB7302 EC7402 EC7601 "
    "EC7801 ED7901 ED7B01 ED7D01 EE7E01 EE8001 EE8101 EF8301 "
    "EF8502 EF8602 F08802 F08A03 F08B03 F08D04 F18F05 F19005 "
    "F19206 F19307 F29508 F29709 F2980A F29A0B F29C0C F39D0D "
    "F39F0E F3A10F F3A211 F3A412 F3A613 F3A714 F3A915 F3AB16 "
    "F4AC17 F4AE19 F4AF1A F4B11B F4B31C F4B41D F4B61F F4B820 "
    "F4B921 F4BB22 F4BD23 F4BF25 F4C026 F4C227 F4C428 F3C529 "
    "F3C72B F3C92C F3CA2D F3CC2E F3CE30 F3CF31 F3D132 F2D333 "
    "F2D535 F2D636 F2D837 F2DA39 F1DB3A F1DD3B F1DF3C F1E13E "
).split()


def hex_to_rgb(hexes):
    """(N,3) float RGB in [0,1] from a sequence of 'rrggbb' strings."""
    return np.array([[int(h.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4)]
                     for h in hexes], dtype=float) / 255.0


ECLIPSE = hex_to_rgb(ECLIPSE_HEX)
EMBER = hex_to_rgb(EMBER_HEX)


def sub_colormap(rgb, start=0.0, stop=1.0, n=256):
    """
    gaepsi2 Colormap built from the [start, stop] fraction of an (N,3) RGB table.

    start=0.25 drops the darkest quarter of the ramp, so the low end of the
    field reads as a visible colour rather than near-black. Values are
    interpolated linearly between table entries, so the result is still smooth.

    Input: rgb ((N,3) float array in [0,1]), start/stop (fractions of the table,
           0 to 1), n (number of entries in the returned colormap)
    Output: gaepsi2 color.Colormap
    """
    rgb = np.asarray(rgb, dtype=float)
    if not 0.0 <= start < stop <= 1.0:
        raise ValueError(f"need 0 <= start < stop <= 1, got start={start}, stop={stop}")
    idx = np.linspace(start, stop, n) * (len(rgb) - 1)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(rgb) - 1)
    frac = (idx - lo)[:, None]
    return color.Colormap(rgb[lo] * (1 - frac) + rgb[hi] * frac)
