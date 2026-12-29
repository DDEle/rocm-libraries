# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GEMMRS_EXP earlyload / earlyadd / earlywait: timing-only reads of the receive slots in the gaps between
main-loop iterations of a FusedA2A=GemmRS RECV work-group (earlyadd: and their add into the accumulators;
earlywait: and a wait for each source's band before its first read). The sums the kernel stores are wrong."""

from dataclasses import dataclass

from rocisa.code import Label, Module
from rocisa.container import GLOBALModifiers, sgpr, vgpr
from rocisa.enum import CacheScope, InstType
from rocisa.instruction import GlobalLoadB32, SAddCU32, SAddU32, SAndB32, SBranch, SCBranchSCC1, SCMovB32, \
  SCmpEQU32, SCmpGeU32, SCmpLtI32, SLoadB64, SLShiftLeftB32, SLShiftRightB32, SMovB32, SMovB64, SMulI32, SSleep, \
  SSubBU32, SSubU32, SWaitCnt, VReadfirstlaneB32, \
  VAddU32, VAndB32, VLShiftLeftB32, VLShiftRightB32, VMovB32, VMulLOU32, VOrB32, VPermB32, MFMAInstruction

from ..Common import clusterEnabled
from ..ExecutionPolicy import isPersistent

NOTE = "fused-RS hideread: "
LOADS_PER_GAP = 32
GAPS_PER_SOURCE = 2
HALF_COLUMNS = 128
B_BLOCKS = 4
# v_perm_b32 selectors: byte pair h of src1 in the low half, byte pair h of src0 in the high half.
PERM_SELECT = (0x05040100, 0x07060302)

@dataclass
class HideReadRegs:
  staging: int
  laneOff: int
  sink: int
  rankW: int
  delta: int
  off: int
  srd: int
  gap: int
  lim: int
  colBytes: int
  src: int
  tmp: int
  ident: int = None
  bBlocks: int = None
  select: int = None
  scratch: int = None
  flagBase: int = None
  want: int = None
  flagOff: int = None
  flagVal: int = None

def hideReadMode():
  from .GlobalWriteBatch import gemmrsExp
  for mode in ("earlywait", "earlyadd", "earlyload"):
    if gemmrsExp(mode):
      return mode
  return None

def hideReadWaitsInLoop(kernel):
  return hideReadMode() == "earlywait" and hideReadEnabled(kernel)

def hideReadEnabled(kernel):
  from .GlobalWriteBatch import gemmrsExp
  return hideReadMode() is not None and gemmrsExp("tdmrecv") and gemmrsExp("wmmaadd") \
    and kernel["ProblemType"]["FusedA2A"] == "GemmRS" and clusterEnabled(kernel["ClusterDim"]) \
    and kernel["HalfPLR"] and not isPersistent(kernel) and kernel["WavefrontSize"] == 32 \
    and kernel["NumThreads"] == 4 * kernel["WavefrontSize"] \
    and kernel["MacroTile0"] == 256 and kernel["MacroTile1"] == 256 \
    and kernel["ProblemType"]["DestDataType"].numBytes() == 2

def emitHideReadSetup(writer, kernel):
  """Before the main loop: registers, FusedMyRank / FusedW / FusedRSRecvDelta, each lane's byte offset from
  SrdD (which already points at the tile's first column) of the first element of its part of the tile, and the
  gap limit (0 in a PUSH work-group)."""
  from .GlobalWriteBatch import fusedA2ALoadFlagBaseByRank, fusedRSBand, fusedRSBandBit, fusedRSSlotBytes, \
    fusedRSWmmaIdentityOnes
  from .Signature import fusedA2AKernArgLayout
  module = Module("fusedRS_hideread_setup")
  sp, vp = writer.sgprPool, writer.vgprPool
  r = HideReadRegs(
    staging=vp.checkOutAligned(4 * LOADS_PER_GAP, 4, "fusedRS_hidereadStaging"),
    laneOff=vp.checkOut(1, "fusedRS_hidereadLaneOff"),
    sink=vp.checkOut(1, "fusedRS_hidereadSink"),
    rankW=sp.checkOutAligned(2, 2, tag="fusedRS_hidereadRankW", preventOverflow=False),
    delta=sp.checkOutAligned(2, 2, tag="fusedRS_hidereadDelta", preventOverflow=False),
    off=sp.checkOutAligned(2, 2, tag="fusedRS_hidereadOff", preventOverflow=False),
    srd=sp.checkOutAligned(4, 4, tag="fusedRS_hidereadSrd", preventOverflow=False),
    gap=sp.checkOut(1, tag="fusedRS_hidereadGap", preventOverflow=False),
    lim=sp.checkOut(1, tag="fusedRS_hidereadLim", preventOverflow=False),
    colBytes=sp.checkOut(1, tag="fusedRS_hidereadColBytes", preventOverflow=False),
    src=sp.checkOut(1, tag="fusedRS_hidereadSrc", preventOverflow=False),
    tmp=sp.checkOutAligned(2, 2, tag="fusedRS_hidereadTmp", preventOverflow=False))
  if hideReadMode() != "earlyload":
    r.ident = vp.checkOutAligned(8, 8, "fusedRS_hidereadIdentity")
    r.bBlocks = vp.checkOutAligned(8 * B_BLOCKS, 8, "fusedRS_hidereadB")
    r.select = vp.checkOut(2, "fusedRS_hidereadSelect")
    r.scratch = vp.checkOutAligned(8 * B_BLOCKS, 8, "fusedRS_hidereadScratch")
  writer.states.hideRead = r
  flagBase = sp.checkOutAligned(4, 4, tag="fusedRS_hidereadFlagBase", preventOverflow=False)
  layout = fusedA2AKernArgLayout()

  module.addComment1("fused-RS hideread setup")
  module.add(SLoadB64(dst=sgpr(r.rankW, 2), base=sgpr("KernArgAddress", 2),
                      soffset=hex(writer.states.fusedA2AKernArgBase + layout["FusedMyRank"]),
                      comment=NOTE + "FusedMyRank, FusedW"))
  module.add(SWaitCnt(kmcnt=0, comment=NOTE + "wait FusedMyRank, FusedW"))
  fusedA2ALoadFlagBaseByRank(module, writer, flagBase, r.rankW, r.tmp)
  module.add(SSubU32(dst=sgpr(r.delta), src0=sgpr(flagBase + 2), src1=sgpr("AddressD"),
                     comment=NOTE + "recv base - AddressD (lo)"))
  module.add(SSubBU32(dst=sgpr(r.delta + 1), src0=sgpr(flagBase + 3), src1=sgpr("AddressD+1"),
                      comment=NOTE + "recv base - AddressD (hi)"))
  fusedRSSlotBytes(module, r.tmp, r.rankW, "myRank")
  module.add(SSubU32(dst=sgpr(r.delta), src0=sgpr(r.delta), src1=sgpr(r.tmp), comment=NOTE + "FusedRSRecvDelta (lo)"))
  module.add(SSubBU32(dst=sgpr(r.delta + 1), src0=sgpr(r.delta + 1), src1=sgpr(r.tmp + 1),
                      comment=NOTE + "FusedRSRecvDelta (hi)"))
  if hideReadMode() == "earlywait":
    r.flagBase = flagBase
    r.want = sp.checkOut(1, tag="fusedRS_hidereadWant", preventOverflow=False)
    r.flagOff = vp.checkOut(1, "fusedRS_hidereadFlagOff")
    r.flagVal = vp.checkOut(1, "fusedRS_hidereadFlagVal")
    fusedRSBandBit(module, r.want, fusedRSBand(module, r.tmp, kernel["ClusterDim"][1]), r.rankW)
    module.add(SSubU32(dst=sgpr(r.tmp), src0=sgpr(r.rankW), src1=1, comment=NOTE + "first source = myRank - 1"))
    module.add(SAddU32(dst=sgpr(r.tmp + 1), src0=sgpr(r.tmp), src1=sgpr(r.rankW + 1), comment=NOTE + "+ W"))
    module.add(SCmpLtI32(src0=sgpr(r.tmp), src1=0, comment=NOTE + "wrapped?"))
    module.add(SCMovB32(dst=sgpr(r.tmp), src=sgpr(r.tmp + 1), comment=NOTE + "first source mod W"))
    emitHideReadFlagLoad(module, r, r.tmp)
  else:
    sp.checkIn(flagBase)

  module.add(SLShiftLeftB32(dst=sgpr(r.colBytes), src=sgpr("StrideD1J"), shiftHex=1, comment=NOTE + "bytes per column"))
  module.add(SLShiftRightB32(dst=sgpr(r.tmp), src=sgpr("WaveIdx"), shiftHex=1, comment=NOTE + "wave >> 1"))
  module.add(SLShiftLeftB32(dst=sgpr(r.tmp), src=sgpr(r.tmp), shiftHex=6, comment=NOTE + "wave's first column in the tile"))
  module.add(VLShiftRightB32(dst=vgpr(r.laneOff), shiftHex=4, src=vgpr("Serial"), comment=NOTE + "lane >> 4"))
  module.add(VAndB32(dst=vgpr(r.laneOff), src0=1, src1=vgpr(r.laneOff), comment=NOTE + "lane group"))
  module.add(VLShiftLeftB32(dst=vgpr(r.laneOff), shiftHex=5, src=vgpr(r.laneOff), comment=NOTE + "* 32 columns"))
  module.add(VAddU32(dst=vgpr(r.laneOff), src0=sgpr(r.tmp), src1=vgpr(r.laneOff), comment=NOTE + "lane's first column in the tile"))
  module.add(VMulLOU32(dst=vgpr(r.laneOff), src0=vgpr(r.laneOff), src1=sgpr("StrideD1J"), comment=NOTE + "* StrideD1J"))
  module.add(SAndB32(dst=sgpr(r.tmp), src0=sgpr("WaveIdx"), src1=1, comment=NOTE + "wave & 1"))
  module.add(SLShiftLeftB32(dst=sgpr(r.tmp), src=sgpr(r.tmp), shiftHex=7, comment=NOTE + "* 128 rows"))
  module.add(SMulI32(dst=sgpr(r.tmp + 1), src0=sgpr("WorkGroup0"), src1=256, comment=NOTE + "WorkGroup0 * MT0"))
  module.add(SAddU32(dst=sgpr(r.tmp), src0=sgpr(r.tmp), src1=sgpr(r.tmp + 1), comment=NOTE + "wave's first row"))
  module.add(VAndB32(dst=vgpr(r.sink), src0=15, src1=vgpr("Serial"), comment=NOTE + "lane & 15"))
  module.add(VLShiftLeftB32(dst=vgpr(r.sink), shiftHex=3, src=vgpr(r.sink), comment=NOTE + "* 8 rows"))
  module.add(VAddU32(dst=vgpr(r.sink), src0=sgpr(r.tmp), src1=vgpr(r.sink), comment=NOTE + "lane's first row"))
  module.add(VAddU32(dst=vgpr(r.laneOff), src0=vgpr(r.laneOff), src1=vgpr(r.sink), comment=NOTE + "lane's element"))
  module.add(VLShiftLeftB32(dst=vgpr(r.laneOff), shiftHex=1, src=vgpr(r.laneOff), comment=NOTE + "lane's byte offset from SrdD"))

  module.add(SMovB64(dst=sgpr(r.srd + 2, 2), src=sgpr("SrdD+2", 2), comment=NOTE + "D's limit and flags"))
  module.add(SMovB32(dst=sgpr(r.gap), src=0, comment=NOTE + "gap = 0"))
  module.add(SAddU32(dst=sgpr(r.tmp), src0=sgpr(r.rankW + 1), src1=sgpr(r.rankW + 1), comment=NOTE + "2 * W"))
  module.add(SSubU32(dst=sgpr(r.tmp), src0=sgpr(r.tmp), src1=GAPS_PER_SOURCE,
                     comment=NOTE + "%u gaps per other source" % GAPS_PER_SOURCE))
  module.add(SMovB32(dst=sgpr(r.lim), src=0, comment=NOTE + "PUSH work-group: no gaps"))
  module.add(SCmpLtI32(src0=sgpr("FusedRSDst"), src1=0, comment=NOTE + "own segment?"))
  module.add(SCMovB32(dst=sgpr(r.lim), src=sgpr(r.tmp), comment=NOTE + "RECV work-group: gap limit"))
  if r.ident is not None:
    for i in range(8):
      module.add(VMovB32(dst=vgpr(r.ident + i), src=0, comment=NOTE + "identity A"))
    for b in range(B_BLOCKS):
      for i in range(4, 8):
        module.add(VMovB32(dst=vgpr(r.bBlocks + 8 * b + i), src=0, comment=NOTE + "B rows K >= 16"))
    fusedRSWmmaIdentityOnes(module, writer, r.ident, NOTE)
    for h, select in enumerate(PERM_SELECT):
      module.add(SMovB32(dst=sgpr(r.tmp), src=hex(select), comment=NOTE + "half %u selector" % h))
      module.add(VMovB32(dst=vgpr(r.select + h), src=sgpr(r.tmp), comment=NOTE + "half %u selector" % h))
  return module

def emitHideReadAdd(module, r, lc):
  """GEMMRS_EXP earlyadd: the previous gap's 4 groups of 8 loads, each group packed into the B of 8 accumulator
  blocks (block i's B VGPR q = half-word i of loads 2q and 2q + 1) and added with identity A: into scratch
  blocks in loop copy 0, into the accumulator blocks of half lc & 1 in the other copies."""
  for group in range(LOADS_PER_GAP // 8):
    for i in range(8):
      b = r.bBlocks + 8 * ((group * 8 + i) % B_BLOCKS)
      for q in range(4):
        lo = r.staging + 4 * (group * 8 + 2 * q) + i // 2
        module.add(VPermB32(dst=vgpr(b + q), src0=vgpr(lo + 4), src1=vgpr(lo), src2=vgpr(r.select + i % 2),
                            comment=NOTE + "B[%u] of block %u, group %u" % (q, i, group)))
      acc = vgpr(r.scratch + 8 * ((group * 8 + i) % B_BLOCKS), 8) if lc == 0 else \
        vgpr("ValuC+%u" % (8 * (32 * (lc & 1) + 8 * group + i)), 8)
      module.add(MFMAInstruction(instType=InstType.INST_BF16, accType=InstType.INST_F32, variant=[16, 16, 32, 1],
                                 mfma1k=False, acc=acc, a=vgpr(r.ident, 8), b=vgpr(b, 8), acc2=acc,
                                 comment=NOTE + "+= previous gap's loads"))

def emitHideReadFlagLoad(module, r, srcS):
  """GEMMRS_EXP earlywait: flagVal = flag[source srcS] of this card's flag block, system scope."""
  module.add(SLShiftLeftB32(dst=sgpr(r.tmp + 1), src=sgpr(srcS), shiftHex=2, comment=NOTE + "flag slot of the source"))
  module.add(VMovB32(dst=vgpr(r.flagOff), src=sgpr(r.tmp + 1), comment=NOTE + "flag slot of the source"))
  module.add(GlobalLoadB32(dst=vgpr(r.flagVal), vaddr=vgpr(r.flagOff), saddr=sgpr(r.flagBase, 2),
                           modifier=GLOBALModifiers(offset=0, scope=CacheScope.SCOPE_SYS), comment=NOTE + "flag[src]"))

def emitHideReadWait(module, writer, r):
  """GEMMRS_EXP earlywait: poll flag[src] until it has the work-group's band bit; the first look is at the
  value the previous gap (or the setup) loaded, the second at a fresh read, the later ones follow a sleep."""
  from .GlobalWriteBatch import FUSED_RS_POLL_SLEEP
  poll = Label(writer.labels.getNameInc("fusedRS_hideread_poll"), "")
  arrived = Label(writer.labels.getNameInc("fusedRS_hideread_arrived"), "")
  def look():
    module.add(VReadfirstlaneB32(dst=sgpr(r.tmp), src=vgpr(r.flagVal), comment=NOTE + "flag[src]"))
    module.add(SAndB32(dst=sgpr(r.tmp), src0=sgpr(r.tmp), src1=sgpr(r.want), comment=NOTE + "& band bit"))
    module.add(SCmpEQU32(src0=sgpr(r.tmp), src1=sgpr(r.want), comment=NOTE + "band arrived?"))
    module.add(SCBranchSCC1(labelName=arrived.getLabelName(), comment=NOTE + "source's band arrived"))
  look()
  module.add(poll)
  emitHideReadFlagLoad(module, r, r.src)
  look()
  module.add(SSleep(simm16=FUSED_RS_POLL_SLEEP, comment=NOTE + "back off between polls"))
  module.add(SBranch(labelName=poll.getLabelName(), comment=NOTE + "poll again"))
  module.add(arrived)

def emitHideReadGap(writer, kernel, lc):
  """Head of loop copy lc: wait for the previous gap's loads, then issue 32 loads (one column of 8 rows
  a lane each) of receive slot (myRank - 1 - gap / 2) mod W, the +128-column half in odd gaps."""
  r = writer.states.hideRead
  module = Module("fusedRS_hideread_gap%u" % lc)
  skip = Label(writer.labels.getNameInc("fusedRS_hideread_skip"), "")
  from .GlobalWriteBatch import fusedRSSlotBytes

  module.add(SCmpGeU32(src0=sgpr(r.gap), src1=sgpr(r.lim), comment=NOTE + "gap >= limit?"))
  module.add(SCBranchSCC1(labelName=skip.getLabelName(), comment=NOTE + "nothing to read"))
  last = r.staging + 4 * (LOADS_PER_GAP - 1)
  if r.ident is None:
    module.add(VOrB32(dst=vgpr(r.sink), src0=vgpr(last), src1=vgpr(last + 3), comment=NOTE + "previous gap's loads landed"))
  else:
    emitHideReadAdd(module, r, lc)
  module.add(Label(writer.labels.getNameInc("fusedRS_hideread_issue"), ""))

  module.add(SLShiftRightB32(dst=sgpr(r.src), src=sgpr(r.gap), shiftHex=1, comment=NOTE + "source index o = gap / 2"))
  module.add(SSubU32(dst=sgpr(r.src), src0=sgpr(r.rankW), src1=sgpr(r.src), comment=NOTE + "myRank - o"))
  module.add(SAddU32(dst=sgpr(r.src), src0=sgpr(r.src), src1=sgpr(r.rankW + 1), comment=NOTE + "+ W"))
  module.add(SSubU32(dst=sgpr(r.src), src0=sgpr(r.src), src1=1, comment=NOTE + "- 1"))
  module.add(SSubU32(dst=sgpr(r.tmp), src0=sgpr(r.src), src1=sgpr(r.rankW + 1), comment=NOTE + "- W"))
  module.add(SCmpGeU32(src0=sgpr(r.src), src1=sgpr(r.rankW + 1), comment=NOTE + ">= W?"))
  module.add(SCMovB32(dst=sgpr(r.src), src=sgpr(r.tmp), comment=NOTE + "src = (myRank - 1 - o) mod W"))
  if r.flagBase is not None:
    emitHideReadWait(module, writer, r)
  fusedRSSlotBytes(module, r.off, r.src, "src")
  module.add(SAddU32(dst=sgpr(r.off), src0=sgpr(r.off), src1=sgpr(r.delta), comment=NOTE + "+ FusedRSRecvDelta (lo)"))
  module.add(SAddCU32(dst=sgpr(r.off + 1), src0=sgpr(r.off + 1), src1=sgpr(r.delta + 1),
                      comment=NOTE + "+ FusedRSRecvDelta (hi)"))
  module.add(SAndB32(dst=sgpr(r.tmp), src0=sgpr(r.gap), src1=1, comment=NOTE + "odd gap?"))
  module.add(SMulI32(dst=sgpr(r.tmp), src0=sgpr(r.tmp), src1=HALF_COLUMNS, comment=NOTE + "the +%u-column half" % HALF_COLUMNS))
  module.add(SMulI32(dst=sgpr(r.tmp), src0=sgpr(r.tmp), src1=sgpr(r.colBytes), comment=NOTE + "in bytes"))
  module.add(SAddU32(dst=sgpr(r.off), src0=sgpr(r.off), src1=sgpr(r.tmp), comment=NOTE + "+ half (lo)"))
  module.add(SAddCU32(dst=sgpr(r.off + 1), src0=sgpr(r.off + 1), src1=0, comment=NOTE + "+ half (hi)"))
  module.add(SAddU32(dst=sgpr(r.srd), src0=sgpr("SrdD+0"), src1=sgpr(r.off), comment=NOTE + "slot SRD (lo)"))
  module.add(SAddCU32(dst=sgpr(r.srd + 1), src0=sgpr("SrdD+1"), src1=sgpr(r.off + 1), comment=NOTE + "slot SRD (hi)"))
  for col in range(LOADS_PER_GAP):
    slot = col % 4 * 8 + col // 4
    module.add(writer.chooseGlobalRead(True, 16, r.staging + 4 * slot, vgpr(r.laneOff), sgpr(r.srd, 4), soffset=0,
                                       offset=0, scope=CacheScope.SCOPE_SYS,
                                       comment=NOTE + "slot src, column %u of the half" % col))
    module.add(SAddU32(dst=sgpr(r.srd), src0=sgpr(r.srd), src1=sgpr(r.colBytes), comment=NOTE + "next column (lo)"))
    module.add(SAddCU32(dst=sgpr(r.srd + 1), src0=sgpr(r.srd + 1), src1=0, comment=NOTE + "next column (hi)"))
  if r.flagBase is not None:
    module.add(SAndB32(dst=sgpr(r.tmp), src0=sgpr(r.gap), src1=1, comment=NOTE + "odd gap?"))
    module.add(SSubU32(dst=sgpr(r.tmp), src0=sgpr(r.src), src1=sgpr(r.tmp), comment=NOTE + "next gap's source"))
    module.add(SAddU32(dst=sgpr(r.tmp + 1), src0=sgpr(r.tmp), src1=sgpr(r.rankW + 1), comment=NOTE + "+ W"))
    module.add(SCmpLtI32(src0=sgpr(r.tmp), src1=0, comment=NOTE + "wrapped?"))
    module.add(SCMovB32(dst=sgpr(r.tmp), src=sgpr(r.tmp + 1), comment=NOTE + "next gap's source mod W"))
    emitHideReadFlagLoad(module, r, r.tmp)
  module.add(SAddU32(dst=sgpr(r.gap), src0=sgpr(r.gap), src1=1, comment=NOTE + "gap += 1"))
  module.add(skip)
  return module

def emitHideReadExit(writer, kernel):
  """After the main loop: wait for the last gap's loads and return the registers."""
  r = writer.states.hideRead
  module = Module("fusedRS_hideread_exit")
  module.add(SWaitCnt(vlcnt=0, comment=NOTE + "last gap's loads"))
  for reg in (r.staging, r.laneOff, r.sink, r.ident, r.bBlocks, r.select, r.scratch, r.flagOff, r.flagVal):
    if reg is not None:
      writer.vgprPool.checkIn(reg)
  for reg in (r.rankW, r.delta, r.off, r.srd, r.gap, r.lim, r.colBytes, r.src, r.tmp, r.flagBase, r.want):
    if reg is not None:
      writer.sgprPool.checkIn(reg)
  writer.states.hideRead = None
  return module
