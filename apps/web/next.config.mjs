const control = process.env.LF_CONTROL_URL || "http://127.0.0.1:8090";
const runtime = process.env.LF_RUNTIME_URL || control;
export default {
  output: "standalone",
  poweredByHeader: false,
  devIndicators: false,
  async rewrites() {
    return [
      { source: "/v1/:path*", destination: runtime + "/v1/:path*" },
      ...[
        "evaluate",
        "retrieve",
        "proofs/:path*",
        "evidence/:path*",
        "models/:id/capabilities",
      ].map((path) => ({
        source: "/lkm/v1/" + path,
        destination: runtime + "/lkm/v1/" + path,
      })),
      { source: "/lkm/:path*", destination: control + "/lkm/:path*" },
      { source: "/auth/:path*", destination: control + "/auth/:path*" },
    ];
  },
};
