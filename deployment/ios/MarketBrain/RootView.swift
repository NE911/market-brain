import SwiftUI
import WebKit

/// Where the app opens: the free online copy (GitHub Pages), the full app on your PC through
/// start_anywhere.bat (Cloudflare) or Tailscale, or the PC on the same Wi-Fi.
struct RootView: View {
    @AppStorage("mb_url") private var url: String = ""
    @State private var editing = false

    var body: some View {
        ZStack {
            Color(red: 0.03, green: 0.05, blue: 0.10).ignoresSafeArea()
            if let u = URL(string: url), !url.isEmpty, !editing {
                WebView(url: u)
                    .ignoresSafeArea(edges: .bottom)
                    .overlay(alignment: .topTrailing) {
                        Button { editing = true } label: {
                            Image(systemName: "gearshape").font(.system(size: 15, weight: .semibold))
                                .padding(9).background(.ultraThinMaterial, in: Circle())
                        }
                        .padding(.trailing, 10).padding(.top, 2).opacity(0.6)
                        .accessibilityLabel("Change address")
                    }
            } else {
                SetupView(url: $url, editing: $editing)
            }
        }
    }
}

struct SetupView: View {
    @Binding var url: String
    @Binding var editing: Bool
    @State private var draft = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 12) {
                Text("Market Brain").font(.system(size: 28, weight: .bold)).foregroundColor(.white)
            }
            Text("Next-session forecasts for NSE and BSE with reasons. Research and paper testing only.")
                .foregroundColor(.white.opacity(0.7))
            Text("Address").font(.footnote.weight(.semibold)).foregroundColor(.white.opacity(0.6))
            TextField("https://yourname.github.io/market-brain/", text: $draft)
                .textInputAutocapitalization(.never).autocorrectionDisabled().keyboardType(.URL)
                .padding(14).background(Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
                .foregroundColor(.white)
            VStack(alignment: .leading, spacing: 6) {
                Text("• Free online copy: your GitHub Pages address (works when the PC is off).")
                Text("• Full app from anywhere: the https://….trycloudflare.com address from start_anywhere.bat (PIN needed).")
                Text("• Private: http://<pc-name>:8790 with Tailscale, or http://192.168.x.x:8790 on home Wi-Fi.")
            }.font(.footnote).foregroundColor(.white.opacity(0.6))
            Button {
                var u = draft.trimmingCharacters(in: .whitespacesAndNewlines)
                if !u.isEmpty && !u.hasPrefix("http") { u = "https://" + u }
                url = u; editing = false
            } label: {
                Text("Open").font(.headline).frame(maxWidth: .infinity).padding(14)
                    .background(LinearGradient(colors: [Color(red: 0.23, green: 0.51, blue: 0.96), Color(red: 0.39, green: 0.40, blue: 0.95)],
                                               startPoint: .leading, endPoint: .trailing), in: RoundedRectangle(cornerRadius: 14))
                    .foregroundColor(.white)
            }
            Spacer()
        }
        .padding(24)
        .onAppear { draft = url }
    }
}

struct WebView: UIViewRepresentable {
    let url: URL

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.websiteDataStore = .default()          // keeps the remote-access PIN cookie and app settings
        let wv = WKWebView(frame: .zero, configuration: cfg)
        wv.isOpaque = false
        wv.backgroundColor = UIColor(red: 0.03, green: 0.05, blue: 0.10, alpha: 1)
        wv.allowsBackForwardNavigationGestures = true
        wv.navigationDelegate = context.coordinator
        let rc = UIRefreshControl()
        rc.addTarget(context.coordinator, action: #selector(Coordinator.refresh(_:)), for: .valueChanged)
        wv.scrollView.refreshControl = rc
        context.coordinator.webView = wv
        wv.load(URLRequest(url: url))
        return wv
    }

    func updateUIView(_ wv: WKWebView, context: Context) {
        if wv.url?.host != url.host { wv.load(URLRequest(url: url)) }
    }

    final class Coordinator: NSObject, WKNavigationDelegate {
        weak var webView: WKWebView?
        @objc func refresh(_ rc: UIRefreshControl) { webView?.reload(); rc.endRefreshing() }

        // Links to other sites (news, reports elsewhere) open in Safari, not inside the app.
        func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                     decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
            if action.navigationType == .linkActivated, let u = action.request.url, u.host != webView.url?.host {
                UIApplication.shared.open(u); decisionHandler(.cancel); return
            }
            decisionHandler(.allow)
        }

        func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) { showError(webView, error) }
        func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) { showError(webView, error) }

        private func showError(_ wv: WKWebView, _ error: Error) {
            let msg = error.localizedDescription.replacingOccurrences(of: "<", with: "&lt;")
            wv.loadHTMLString("""
            <html><body style="background:#070c18;color:#e8eef8;font:17px -apple-system;padding:32px">
            <h2>Can't reach Market Brain</h2><p>\(msg)</p>
            <p style="color:#94a4bd">Check that the PC is on and the app is running, or use the online copy. Tap the gear to change the address. Pull down to retry.</p>
            </body></html>
            """, baseURL: nil)
        }
    }
}
