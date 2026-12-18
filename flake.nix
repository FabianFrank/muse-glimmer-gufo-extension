{
  description = "Muse Glimmer 1.5 for Gufo (pinned source-extension package)";
  inputs.gufo.url = "github:gufo-org/gufo/59699ad02f733decbef02badcf1620835b6186cb";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
  };
}
