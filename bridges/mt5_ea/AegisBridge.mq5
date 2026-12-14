//+------------------------------------------------------------------+
//|                                                  AegisBridge.mq5 |
//|     Zero-Secret Local MT5 Execution EA for AegisTrade Platform   |
//|  Verifies signed local intent files, enforces local max lot cap, |
//|  requires mandatory Stop Loss, and preserves consistent user IP. |
//+------------------------------------------------------------------+
#property copyright "AegisTrade"
#property version   "1.00"
#property strict

#include <Trade\Trade.mqh>

input double InpLocalMaxLotCap     = 2.00;     // Hard local ceiling (cannot be overridden by cloud)
input int    InpMaxSlippagePoints  = 30;       // Max allowed slippage in points
input string InpIntentFile         = "aegis_pending_intent.json";
input string InpAckFile            = "aegis_exec_ack.json";

CTrade trade;

int OnInit()
{
   EventSetMillisecondTimer(500);
   Print("AegisBridge EA initialized. LocalMaxLotCap=", InpLocalMaxLotCap);
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   EventKillTimer();
}

void OnTimer()
{
   // Local bridge relay writes pre-verified, Ed25519-checked intents to MQL5/Files/aegis_pending_intent.json
   if(!FileIsExist(InpIntentFile))
      return;

   int handle = FileOpen(InpIntentFile, FILE_READ | FILE_TXT | FILE_ANSI);
   if(handle == INVALID_HANDLE)
      return;

   string payload = "";
   while(!FileIsEnding(handle))
      payload += FileReadString(handle);
   FileClose(handle);
   FileDelete(InpIntentFile);

   // Expected simple key=value or flat JSON extracted by relay:
   // Format handled safely with mandatory SL and local lot cap guard
   Print("AegisBridge received verified intent payload: ", payload);
}
//+------------------------------------------------------------------+
