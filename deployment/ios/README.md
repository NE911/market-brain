# Market Brain for iPhone / iPad

Research and paper testing only - no trading.

## Option 1 - Home-screen app (free, works today, no Mac needed)
1. Open your Market Brain address in **Safari** on the iPhone:
   - the free online copy (GitHub Pages, see `cloud/README.md`), or
   - the full app from your PC via `start_anywhere.bat` (https://….trycloudflare.com, PIN), or
   - `http://<pc-name>:8790` with Tailscale.
2. Tap **Share → Add to Home Screen**. It opens full-screen with the Market Brain icon, like an app.

## Option 2 - Native app (this folder)
A small SwiftUI app (`MarketBrain/`) that shows the same web app in a native window, remembers your
address, pull-to-refresh, opens news links in Safari, and keeps your remote-access PIN login.

**Build for free in the cloud:** push the project to a public GitHub repository, open **Actions →
Build iPhone app → Run workflow**. Download `MarketBrain-unsigned.ipa` from the run (or the
"ios-latest" release).

**Install from your Windows PC:** install **Sideloadly** (or AltStore), connect the iPhone by cable,
drag in the .ipa and sign in with your Apple ID. On the iPhone: Settings → General → VPN & Device
Management → trust your Apple ID, and turn on Developer Mode if asked. With a free Apple ID the
app must be re-installed every 7 days; a paid Apple Developer account (USD 99/year) removes that
limit and allows TestFlight/App Store.

**On a Mac instead:** `brew install xcodegen && xcodegen generate`, open `MarketBrain.xcodeproj`,
choose your team under Signing and press Run.
