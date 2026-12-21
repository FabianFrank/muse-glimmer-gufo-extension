{
  description = "Muse Glimmer 1.5 for Gufo (pinned source-extension package)";
  inputs.gufo.url = "github:gufo-org/gufo/6162ae2b8e6a1368fa421eddf60ecca300c2869d";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
  };
}
